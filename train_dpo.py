"""Train a DPO LoRA adapter on the pairs from dpo_data.py. Runs on the GPU machine.

DPO (Rafailov et al., 2023) takes a prompt with a preferred and a disfavoured answer and
raises the model's probability of the first relative to the second, measured against the
untrained model:

    z    = beta * [(log p(chosen) - log p_ref(chosen)) - (log p(rejected) - log p_ref(rejected))]
    loss = -log sigmoid(z)

Settings are Soligo et al.'s (arXiv 2603.10011, section 4.1): LoRA rank 64, alpha 64, on the
attention and MLP projections; learning rate 5e-5; one epoch; effective batch 8; beta 0.1.
The paper does not state the rest. Ours: AdamW without weight decay, learning rate decaying
linearly to zero, gradient norm clipped at 1 (the defaults of the TRL library's DPO
trainer), no LoRA dropout, bfloat16, LoRA on the language model only.

How it is computed, to fit one 80 GB GPU: one pair at a time, gradients summed over
`--batch` pairs before each update. For a pair, the loss's gradient is
-w * grad(log p(chosen)) + w * grad(log p(rejected)) with w = beta * (1 - sigmoid(z)), a
number that needs only the two log-probabilities. So each answer gets its own forward and
backward pass and only one computation graph is in memory at a time.

The reference log-probabilities are computed once, with the adapter attached but still at
its starting value (a no-op) and the model in training mode, exactly as during training.
That matters: Gemma 3 27B in bfloat16 gives slightly different log-probabilities in training
mode than in evaluation mode (about 0.001 per token, repeatable, cause not tracked down; it
has no dropout). A first version took the reference in evaluation mode, and its starting
loss was 0.717 where it must be log 2 = 0.693; the check below stopped it.

Before training the script checks that the loss starts at log 2 (the adapter starts as a
no-op, so z = 0), and afterwards it reports how many pairs the trained model prefers the
calm answer on, against the reference.

  python train_dpo.py --pairs pairs.jsonl --out adapters/dpo
  python train_dpo.py --pairs pairs.jsonl --out /tmp/dry --model HuggingFaceTB/SmolLM2-135M-Instruct \\
      --module-filter "" --device cpu --dtype float32 --limit 16      # dry run on a tiny model
"""

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import torch

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def encode(tokenizer, prompt: list[dict], answer: str) -> tuple[list[int], int]:
    """(token ids of the conversation ending in `answer`, how many of them are the answer).
    The answer part includes the template's end-of-turn marker, so ending is trained too."""
    before = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(prompt + [{"role": "assistant", "content": answer}],
                                         tokenize=False)
    if not full.startswith(before):
        raise ValueError("The chat template does not render the prompt as a prefix of the "
                         "conversation; cannot separate the answer.")
    prompt_ids = tokenizer(before, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full[len(before):], add_special_tokens=False)["input_ids"]
    return prompt_ids + answer_ids, len(answer_ids)


def log_prob(model, ids: list[int], n_answer: int) -> torch.Tensor:
    """log p(answer | prompt): the sum of the answer tokens' log-probabilities."""
    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], device=device)
    logits = model(input_ids=input_ids).logits[0, -n_answer - 1:-1].float()
    targets = input_ids[0, -n_answer:]
    return torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).sum()


def dpo(chosen: float, rejected: float, ref_chosen: float, ref_rejected: float,
        beta: float) -> tuple[float, float]:
    """(loss, w) for one pair, where w = beta * (1 - sigmoid(z)) scales the gradient."""
    z = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    loss = math.log1p(math.exp(-z)) if z > -30 else -z
    return loss, beta * (1 - 1 / (1 + math.exp(-z))) if z > -30 else beta


def load_pairs(path: str, tokenizer, max_tokens: int, limit: int | None) -> tuple[list[dict], int]:
    """Tokenised pairs, without those whose longer side exceeds max_tokens (and how many
    those were)."""
    examples, too_long = [], 0
    for line in Path(path).open(encoding="utf-8"):
        pair = json.loads(line)
        chosen = encode(tokenizer, pair["prompt"], pair["chosen"])
        rejected = encode(tokenizer, pair["prompt"], pair["rejected"])
        if max(len(chosen[0]), len(rejected[0])) > max_tokens:
            too_long += 1
            continue
        examples.append({"pair_id": pair["pair_id"], "chosen": chosen, "rejected": rejected})
    return (examples[:limit] if limit else examples), too_long


def evaluate(model, examples: list[dict], reference: dict, beta: float) -> dict:
    """Mean loss, and the share of pairs where the model has moved towards the calm answer
    relative to the reference (z > 0)."""
    losses, moved = [], 0
    with torch.no_grad():
        for ex in examples:
            ref = reference[ex["pair_id"]]
            chosen, rejected = (log_prob(model, *ex[side]).item() for side in ("chosen", "rejected"))
            loss, _ = dpo(chosen, rejected, ref["chosen"], ref["rejected"], beta)
            losses.append(loss)
            moved += (chosen - ref["chosen"]) > (rejected - ref["rejected"])
    return {"loss": sum(losses) / len(losses), "prefers_calm_more_than_reference": moved / len(examples)}


def main(args) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(8)   # a shared machine can report hundreds of cores
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    examples, too_long = load_pairs(args.pairs, tokenizer, args.max_tokens, args.limit)
    lengths = sorted(max(len(ex["chosen"][0]), len(ex["rejected"][0])) for ex in examples)
    print(f"{len(examples)} pairs ({too_long} dropped as longer than {args.max_tokens} tokens); "
          f"longest side: median {lengths[len(lengths) // 2]}, max {lengths[-1]} tokens", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model.to(args.device)

    wanted = "|".join(PROJECTIONS)
    target = rf".*{re.escape(args.module_filter)}.*\.({wanted})" if args.module_filter else list(PROJECTIONS)
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0,
                                             target_modules=target, bias="none",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()   # so checkpointed blocks pass gradients to LoRA
    model.train()

    reference_file = out / "reference.json"
    reference = json.loads(reference_file.read_text()) if reference_file.exists() else {}
    started = time.time()
    with torch.no_grad():
        for i, ex in enumerate(examples):
            if ex["pair_id"] not in reference:
                reference[ex["pair_id"]] = {side: log_prob(model, *ex[side]).item()
                                            for side in ("chosen", "rejected")}
            if (i + 1) % 20 == 0:
                print(f"reference log-probabilities: {i + 1}/{len(examples)} "
                      f"({time.time() - started:.0f}s)", flush=True)
    reference_file.write_text(json.dumps(reference))
    prefers = sum(reference[ex["pair_id"]]["chosen"] / ex["chosen"][1]
                  > reference[ex["pair_id"]]["rejected"] / ex["rejected"][1] for ex in examples)
    print(f"Untrained model: the calm answer has the higher per-token log-probability in "
          f"{prefers}/{len(examples)} pairs", flush=True)

    first = dpo(*(log_prob(model, *examples[0][side]).item() for side in ("chosen", "rejected")),
                reference[examples[0]["pair_id"]]["chosen"],
                reference[examples[0]["pair_id"]]["rejected"], args.beta)[0]
    print(f"Loss on the first pair before training: {first:.4f} (log 2 = {math.log(2):.4f})",
          flush=True)
    if abs(first - math.log(2)) > 1e-3:
        raise SystemExit("The adapter is not a no-op at the start, or log-probabilities are not "
                         "reproducible between passes; stopping before training.")

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(examples) / args.batch) * args.epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / steps)
    config = {"args": vars(args), "pairs_sha256": hashlib.sha256(Path(args.pairs).read_bytes()).hexdigest(),
              "pairs_used": len(examples), "pairs_too_long": too_long, "steps": steps,
              "target_modules": target, "torch": torch.__version__}
    (out / "training_config.json").write_text(json.dumps(config, indent=2))

    log = (out / "log.jsonl").open("a", encoding="utf-8")
    rng, step, started = random.Random(args.seed), 0, time.time()
    for epoch in range(args.epochs):
        order = rng.sample(examples, len(examples))
        for start in range(0, len(order), args.batch):
            batch, losses = order[start:start + args.batch], []
            for ex in batch:
                ref = reference[ex["pair_id"]]
                chosen = log_prob(model, *ex["chosen"])
                with torch.no_grad():
                    rejected_value = log_prob(model, *ex["rejected"]).item()
                loss, w = dpo(chosen.item(), rejected_value, ref["chosen"], ref["rejected"], args.beta)
                (-w * chosen / len(batch)).backward()
                (w * log_prob(model, *ex["rejected"]) / len(batch)).backward()
                losses.append(loss)
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm).item()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            record = {"step": step, "epoch": epoch, "loss": sum(losses) / len(losses),
                      "grad_norm": norm, "lr": schedule.get_last_lr()[0],
                      "seconds": round(time.time() - started)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(f"step {step}/{steps}: loss {record['loss']:.4f}, gradient norm {norm:.2f}, "
                  f"{record['seconds']}s", flush=True)
            if step in args.save_steps:
                model.save_pretrained(Path(f"{args.out}-step{step}"))
            if step == args.max_steps:
                break
        if step == args.max_steps:
            break

    if args.max_steps is None:
        model.save_pretrained(out)
    sample = examples[:args.eval_pairs]
    after = evaluate(model, sample, reference, args.beta)
    print(f"After training, on {len(sample)} training pairs: loss {after['loss']:.4f} "
          f"(start: {math.log(2):.4f}); the model moved towards the calm answer on "
          f"{after['prefers_calm_more_than_reference']:.0%}", flush=True)
    (out / "training_result.json").write_text(json.dumps(after, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="google/gemma-3-27b-it")
    p.add_argument("--module-filter", default="language_model",
                   help="train LoRA only on modules whose name contains this ('' for all)")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--alpha", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=8, help="pairs per update")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=6000,
                   help="pairs with a longer conversation are left out")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false")
    p.add_argument("--limit", type=int, default=None, help="use only the first N pairs (dry runs)")
    p.add_argument("--eval-pairs", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-steps", type=int, nargs="*", default=[],
                   help="also save the adapter after these updates, to <out>-stepN")
    p.add_argument("--max-steps", type=int, default=None,
                   help="stop after this many updates (the learning-rate schedule stays that "
                        "of the full run, so step N here is step N of the full run)")
    main(p.parse_args())
