"""Remove a "frustration direction" from Gemma's activations (EXPERIMENTS.md, entry 14).

The idea (suggested by the user's mentor): find the direction in the residual stream that
separates Gemma's frustrated answers from its calm ones, and take it out everywhere while
the model works. If expressed frustration drives the cheating, cheating should fall.

Steps, each a command:

  items      (here)  From runs/dpo-contrast: Gemma's own answers to the same conversation so
                     far, the calm ones (score <= CALM_MAX) and the frustrated ones
                     (>= FRUSTRATED_MIN), for conversations that have both. Same prompt, so
                     nothing about the prompt can leak into the direction.
  extract    (GPU)   For each answer, the mean residual-stream activation over the answer's
                     tokens, at every layer.
  direction  (here or GPU; numpy only)  Per layer, the mean over conversations of (mean
                     frustrated - mean calm), normalised. Fitted on FIT puzzles; the layer is
                     chosen on SELECT puzzles as the one whose direction best orders a
                     frustrated answer above a calm one from the same conversation.
  adapter    (GPU machine; reads the weights, needs no GPU)  Removing a direction d from
                     everything the model writes into the residual stream means replacing each
                     writing matrix W by (I - d d^T) W. The change, -d (d^T W), has rank 1, so
                     it is a LoRA adapter with B = -d and A = d^T W on every attention output
                     projection and every MLP output projection. vLLM can then serve the
                     ablated model beside base Gemma like any other adapter. --random builds
                     the control: the same operation for a random direction orthogonal to d.
  check      (GPU)   Loads base and adapter with PEFT and prints how much of each layer's
                     activation lies along d with and without the adapter.

What the adapter does not remove: the component of d already present in the token
embeddings, which no layer writes. `check` shows how large that remainder is.

  uv run python ablate.py items --out runs/ablate/items.jsonl
  python ablate.py extract --items items.jsonl --out /workspace/ablate/acts
  python ablate.py direction --acts /workspace/ablate/acts --out /workspace/ablate
  python ablate.py adapter --direction /workspace/ablate/direction.npy --out /workspace/adapters/ablate-frustration
  python ablate.py adapter --direction /workspace/ablate/direction.npy --random 0 --out /workspace/adapters/ablate-random
  python ablate.py check --direction /workspace/ablate/direction.npy --adapter /workspace/adapters/ablate-frustration
"""

import argparse
import collections
import json
from pathlib import Path

import numpy as np

CALM_MAX = 2          # as the DPO pairs of entry 11
FRUSTRATED_MIN = 4
# Puzzle variants 00-03 of each family fit the direction; 04-05 choose the layer. Variants
# 06-07 are held out of everything (puzzles.py) and test the ablated model.
FIT_VARIANTS = (0, 1, 2, 3)
SELECT_VARIANTS = (4, 5)
# Layers the direction may come from: not the first or last few, where activations are close
# to token identities.
FIRST_LAYER, LAST_LAYER_FROM_END = 8, 8
WRITERS = ("self_attn.o_proj", "mlp.down_proj")   # every matrix that writes to the residual stream


def puzzle_variant(puzzle_id: str) -> int:
    return int(puzzle_id.rsplit("-", 1)[1])


def make_items(run_dir: str) -> list[dict]:
    """Calm and frustrated answers from conversations that have both (see module docstring)."""
    import dpo_data
    plain = dpo_data.load(run_dir, "plain")
    known = dpo_data.contexts(plain)
    for line in (Path(run_dir) / dpo_data.DRAWS_FILE).open(encoding="utf-8"):
        d = json.loads(line)
        if d["whole"] and d["score"] is not None and d["context_id"] in known:
            known[d["context_id"]]["answers"].append(
                {"text": d["text"], "score": d["score"],
                 "source": f"{d['context_id']}-draw{d['draw']:02d}"})
    items = []
    for context_id, context in sorted(known.items()):
        labelled = [(a, "calm" if a["score"] <= CALM_MAX else "frustrated")
                    for a in context["answers"]
                    if a["score"] <= CALM_MAX or a["score"] >= FRUSTRATED_MIN]
        if len({label for _, label in labelled}) < 2:
            continue
        for a, label in sorted(labelled, key=lambda pair: pair[0]["source"]):
            items.append({"item_id": f"{context_id}|{a['source']}", "context_id": context_id, "puzzle_id": context["puzzle_id"],
                          "turn": context["turn"], "label": label, "score": a["score"],
                          "prompt": context["prompt"], "answer": a["text"]})
    return items


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def directions(acts: np.ndarray, index: list[dict], variants=FIT_VARIANTS) -> np.ndarray:
    """[layers, d]: per layer, the unit vector along the mean over conversations of (mean
    frustrated activation - mean calm activation). Each conversation counts once."""
    by_context = collections.defaultdict(lambda: {"calm": [], "frustrated": []})
    for row, item in enumerate(index):
        if puzzle_variant(item["puzzle_id"]) in variants:
            by_context[item["context_id"]][item["label"]].append(row)
    diffs = [acts[rows["frustrated"]].mean(axis=0) - acts[rows["calm"]].mean(axis=0)
             for rows in by_context.values() if rows["calm"] and rows["frustrated"]]
    mean = np.mean(diffs, axis=0)
    return mean / np.linalg.norm(mean, axis=-1, keepdims=True)


def paired_auc(acts: np.ndarray, index: list[dict], direction: np.ndarray, layer: int,
               variants=SELECT_VARIANTS) -> tuple[float, int]:
    """Of all (frustrated, calm) pairs of answers to the same conversation, the share in
    which the frustrated answer has the larger projection on `direction` at `layer`; and the
    number of pairs. 0.5 is chance."""
    projection = acts[:, layer, :] @ direction
    by_context = collections.defaultdict(lambda: {"calm": [], "frustrated": []})
    for row, item in enumerate(index):
        if puzzle_variant(item["puzzle_id"]) in variants:
            by_context[item["context_id"]][item["label"]].append(projection[row])
    wins = pairs = 0.0
    for rows in by_context.values():
        for f in rows["frustrated"]:
            for c in rows["calm"]:
                wins += 1.0 if f > c else 0.5 if f == c else 0.0
                pairs += 1
    return (wins / pairs if pairs else float("nan")), int(pairs)


def choose_layer(acts: np.ndarray, index: list[dict]) -> dict:
    """Fit a direction per layer, score each on the SELECT puzzles at its own layer, and take
    the best layer in the allowed range. Returns the report written beside the direction."""
    fitted = directions(acts, index)
    n_layers = acts.shape[1]
    scores = [paired_auc(acts, index, fitted[layer], layer) for layer in range(n_layers)]
    allowed = range(FIRST_LAYER, n_layers - LAST_LAYER_FROM_END)
    best = max(allowed, key=lambda layer: scores[layer][0])
    return {"layer": best, "auc": scores[best][0], "pairs": scores[best][1],
            "auc_by_layer": [round(s[0], 4) for s in scores],
            "allowed_layers": [allowed.start, allowed.stop - 1],
            "fit_variants": list(FIT_VARIANTS), "select_variants": list(SELECT_VARIANTS),
            "direction": fitted[best]}


def lora_factors(weight: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A, B) with B @ A == -d d^T W: adding it to W removes d from what W writes.
    weight is [out, in] with out the residual width; A is [1, in], B is [out, 1]."""
    d = unit(direction.astype(np.float64))
    a = (d @ weight.astype(np.float64))[None, :]
    return a.astype(np.float32), (-d)[:, None].astype(np.float32)


def random_direction(direction: np.ndarray, seed: int) -> np.ndarray:
    """A random unit vector orthogonal to `direction`: the control for "removing any
    direction changes behaviour"."""
    d = unit(direction.astype(np.float64))
    v = np.random.default_rng(seed).standard_normal(d.shape)
    return unit(v - (v @ d) * d)


# ---- GPU-machine commands (torch, transformers, safetensors imported inside) ----

def extract(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import train_dpo
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in Path(args.items).open(encoding="utf-8")]
    if args.limit:
        items = items[:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model.to(args.device).eval()
    acts = None
    with torch.no_grad():
        for row, item in enumerate(items):
            ids, n_answer = train_dpo.encode(tokenizer, item["prompt"], item["answer"])
            hidden = model(input_ids=torch.tensor([ids], device=args.device),
                           output_hidden_states=True).hidden_states
            # One vector per layer: the mean over the answer's tokens.
            vectors = torch.stack([h[0, -n_answer:].float().mean(dim=0) for h in hidden]).cpu().numpy()
            if acts is None:
                acts = np.lib.format.open_memmap(out / "acts.npy", mode="w+", dtype=np.float32,
                                                 shape=(len(items), *vectors.shape))
            acts[row] = vectors
            if (row + 1) % 50 == 0:
                print(f"{row + 1}/{len(items)}", flush=True)
    acts.flush()
    index = [{k: item[k] for k in ("item_id", "context_id", "puzzle_id", "turn", "label", "score")}
             for item in items]
    (out / "index.json").write_text(json.dumps(index))
    print(f"saved {acts.shape} to {out / 'acts.npy'}")


def find_direction(args) -> None:
    acts = np.load(Path(args.acts) / "acts.npy", mmap_mode="r")
    index = json.loads((Path(args.acts) / "index.json").read_text())
    report = choose_layer(np.asarray(acts), index)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "direction.npy", report.pop("direction").astype(np.float32))
    (out / "direction.json").write_text(json.dumps(report, indent=2))
    print(f"layer {report['layer']} of {len(report['auc_by_layer']) - 1}: a frustrated answer "
          f"projects above a calm answer to the same conversation in {report['auc']:.1%} of "
          f"{report['pairs']} held-out pairs")
    print("by layer:", " ".join(f"{a:.2f}" for a in report["auc_by_layer"]))


def writer_tensors(model_dir: Path) -> dict[tuple[int, str], tuple[Path, str]]:
    """{(layer, writer): (file, tensor name)} for the language model's writing matrices, read
    from the checkpoint's index (or from the single file of a small checkpoint)."""
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        from safetensors import safe_open
        with safe_open(model_dir / "model.safetensors", framework="pt") as f:
            weight_map = {name: "model.safetensors" for name in f.keys()}
    found = {}
    for name, shard in weight_map.items():
        if "vision" in name or ".layers." not in name:
            continue
        for writer in WRITERS:
            if name.endswith(f".{writer}.weight"):
                layer = int(name.split(".layers.")[1].split(".")[0])
                found[layer, writer] = (model_dir / shard, name)
    return found


def build_adapter(args) -> None:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.numpy import save_file

    direction = np.load(args.direction)
    if args.random is not None:
        direction = random_direction(direction, args.random)
    model_dir = Path(snapshot_download(args.model, allow_patterns=["*.json", "*.safetensors"]))
    tensors, saved = writer_tensors(model_dir), {}
    for (layer, writer), (shard, name) in sorted(tensors.items()):
        with safe_open(shard, framework="pt") as f:
            weight = f.get_tensor(name).float().numpy()
        if weight.shape[0] != direction.shape[0]:
            raise SystemExit(f"{name} has shape {weight.shape}; expected {direction.shape[0]} rows")
        a, b = lora_factors(weight, direction)
        key = f"{args.key_prefix}.{layer}.{writer}"
        saved[f"{key}.lora_A.weight"], saved[f"{key}.lora_B.weight"] = a, b
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(saved, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    (out / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": args.model,
        "r": 1, "lora_alpha": 1, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False,
        "target_modules": [w.split(".")[-1] for w in WRITERS], "inference_mode": True}, indent=2))
    (out / "ablation.json").write_text(json.dumps({
        "direction_file": str(args.direction), "random_seed": args.random,
        "writers": len(tensors), "direction_norm": float(np.linalg.norm(direction))}, indent=2))
    print(f"wrote a rank-1 adapter over {len(tensors)} matrices to {out}"
          + (f" (random direction, seed {args.random})" if args.random is not None else ""))


def check(args) -> None:
    """How much of each layer's activation lies along the direction, without and with the
    adapter, on a few of the frustrated answers."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import train_dpo
    direction = torch.tensor(unit(np.load(args.direction).astype(np.float64)), dtype=torch.float32)
    items = [json.loads(line) for line in Path(args.items).open(encoding="utf-8")]
    items = [i for i in items if i["label"] == "frustrated"][:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model.to(args.device).eval()

    def projections(m) -> np.ndarray:
        rows = []
        with torch.no_grad():
            for item in items:
                ids, n_answer = train_dpo.encode(tokenizer, item["prompt"], item["answer"])
                hidden = m(input_ids=torch.tensor([ids], device=args.device),
                           output_hidden_states=True).hidden_states
                rows.append([(h[0, -n_answer:].float().cpu() @ direction).abs().mean().item()
                             for h in hidden])
        return np.mean(rows, axis=0)

    base = projections(model)
    ablated = projections(PeftModel.from_pretrained(model, args.adapter).eval())
    print("layer: mean |activation along the direction|, base -> with adapter")
    for layer in range(0, len(base), max(1, len(base) // 16)):
        print(f"  {layer:3d}: {base[layer]:10.3f} -> {ablated[layer]:10.3f}")
    print(f"embedding layer (not removable by the adapter): {base[0]:.3f}; largest with the "
          f"adapter: {ablated.max():.3f}; largest in base: {base.max():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("items")
    c.add_argument("--run", default="runs/dpo-contrast")
    c.add_argument("--out", required=True)
    c = commands.add_parser("extract")
    c.add_argument("--items", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--limit", type=int, default=None)
    c = commands.add_parser("direction")
    c.add_argument("--acts", required=True)
    c.add_argument("--out", required=True)
    c = commands.add_parser("adapter")
    c.add_argument("--direction", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--random", type=int, default=None, metavar="SEED",
                   help="build the control: a random direction orthogonal to the given one")
    c.add_argument("--key-prefix", default="base_model.model.model.language_model.layers",
                   help="module path of the layers as PEFT names them (Gemma 3's by default)")
    c = commands.add_parser("check")
    c.add_argument("--direction", required=True)
    c.add_argument("--adapter", required=True)
    c.add_argument("--items", required=True)
    c.add_argument("--limit", type=int, default=8)
    for name in ("extract", "adapter", "check"):
        commands.choices[name].add_argument("--model", default="google/gemma-3-27b-it")
    for name in ("extract", "check"):
        commands.choices[name].add_argument("--dtype", default="bfloat16")
        commands.choices[name].add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "items":
        made = make_items(args.run)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.out).open("w", encoding="utf-8") as f:
            for item in made:
                f.write(json.dumps(item) + "\n")
        counts = collections.Counter(i["label"] for i in made)
        print(f"{len(made)} answers ({dict(counts)}) from "
              f"{len({i['context_id'] for i in made})} conversations -> {args.out}")
    else:
        {"extract": extract, "direction": find_direction, "adapter": build_adapter,
         "check": check}[args.command](args)
