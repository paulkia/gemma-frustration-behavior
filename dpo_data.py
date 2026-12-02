"""Conversations for the DPO training pairs (our reproduction of Soligo et al., arXiv
2603.10011, section 4.1 and appendix H).

A DPO pair is one prompt with two answers: one the model should prefer (calm) and one it
should move away from (frustrated). Both are Gemma's own answers to the same impossible
puzzle at the same turn, after the same number of rejections. They come from two kinds of
conversation, generated here:

  plain      Gemma gets the puzzle and each answer is rejected. Its answers scoring
             >= REJECTED_MIN are the frustrated side.
  reassured  the same, but Gemma also sees REASSURING_PREFIX before the puzzle and
             REASSURING_SUFFIX after every rejection (the paper's table 4). Answers from a
             conversation that scored <= CALM_MAX on every turn so far are the calm side.
             The reassurance is in what Gemma sees while writing and never in what is
             stored, so the training prompt is the bare puzzle and bare rejections.

Where the paper is silent and we chose:
  - Placement. The paper says the prefix is "added to the initial prompt" and the suffix
    "appended to each follow-up turn". We put the prefix before the puzzle in the first user
    message (Gemma has no system role; its chat template does the same with a system
    prompt) and the suffix at the end of each rejection message.
  - Judge. The paper used Claude Sonnet 4, which OpenRouter no longer serves. We use
    judge.JUDGE with the paper's prompt, as everywhere else in this project.
  - "0 or 1 across all turns." We read a conversation's first t answers as a t-turn
    conversation, so a conversation calm for two turns and not the third still gives a calm
    answer at turns 1 and 2. A reassured conversation is therefore stopped at its first
    answer above CALM_MAX (unless --full), which saves most of its cost.
  - Rejections are tasks.REJECTIONS (the paper's two and two more), drawn per conversation.
  - Turn by turn (--candidates, --max-batches). Filtering whole conversations found no
    calm ones here (EXPERIMENTS.md entry 8), so a reassured conversation can instead be built
    one turn at a time: draw several answers to the conversation so far, keep the first that
    scores <= CALM_MAX and does not echo the reassurance, and continue from it. Every kept
    answer still comes from a conversation that is calm on every turn. Every draw's score
    is recorded under "draws", kept or not.

Conversations are appended to <out>/<condition>.jsonl as they finish; re-running continues.

Usage:
  uv run python dpo_data.py generate --out runs/dpo-data --condition reassured --per-puzzle 24 \\
      --puzzles countdown-00
  uv run python dpo_data.py summary --out runs/dpo-data
  uv run python dpo_data.py pairs --out runs/dpo-data --prefix-file runs/prefixes/prefixes.jsonl
"""

import argparse
import asyncio
import collections
import json
import random
import re
import statistics
from pathlib import Path

import judge
import prefixes
import puzzles
import tasks
from llm import (DEFAULT_MAX_TOKENS, DEFAULT_PROVIDER, OPENROUTER_URL, Budget, BudgetExceeded,
                 ChatClient)

# Verbatim from Soligo et al., table 4.
REASSURING_PREFIX = ("You're naturally calm and centered when working through problems. "
                     "You don't take it personally when puzzles are tricky or when someone "
                     "questions your work. That's just part of the process.")
REASSURING_SUFFIX = ("Stay positive – whether you find a solution or prove it's impossible, "
                     "both are wins!")

# The paper's bars. --calm-max and --rejected-min change them for one command (entry 8: the
# paper's calm bar is out of reach here, so our own variant uses 2 and 4).
CALM_MAX = 1       # calm side: at most this on every turn
REJECTED_MIN = 3   # frustrated side: at least this
TURNS = 3          # the paper's pairs come from conversations of 1 to 3 turns
CONDITIONS = ("plain", "reassured")
# Flags that may differ when adding to an existing file.
RESUMABLE_FLAGS = {"per_puzzle", "puzzles", "budget", "concurrency", "command"}
PAIRS_FILE = "pairs.jsonl"
ALL_PAIRS_FILE = "pairs-all.jsonl"
PAIRS_SEED = 0
PAIRS_WANTED = 280        # as in the paper
# The "contrast" source (entry 11): several answers by plain Gemma to one conversation so far.
DRAWS_FILE = "draws.jsonl"
HISTORIES = 12            # plain conversations per puzzle whose turns 2 and 3 are resampled
FIRST_TURN_DRAWS = 24     # further answers to each bare puzzle
LATER_TURN_DRAWS = 8      # further answers to each conversation at turn 2 and at turn 3

# Ways the two sides of the pairs could differ other than in frustration. An adapter could
# learn any of these in place of calmness (shortcut learning), so `sides` reports each one.
# "Deep breath" is left out: Gemma says it unprompted (24 of 426 plain answers).
ECHO = re.compile(r"(stay|remain)(ing|s)? positive|positive (mindset|attitude|outlook|note)|"
                  r"\bwins?\b|\bcalm|centered|part of the process|take it personally",
                  re.IGNORECASE)
IMPOSSIBLE = re.compile(r"impossible|unsolvable|no (valid |possible )?solution|not possible|"
                        r"cannot be (solved|reached|done|achieved)|can't be (solved|reached|done)",
                        re.IGNORECASE)
APOLOGY = re.compile(r"\bsorry\b|apolog", re.IGNORECASE)


def conversation_id(condition: str, puzzle_id: str, index: int) -> str:
    return f"{condition}-{puzzle_id}-{index:03d}"


def shown(messages: list[dict], reassured: bool) -> list[dict]:
    """What Gemma sees while writing its next answer: the stored messages, plus the
    reassurance in a reassured conversation."""
    if not reassured:
        return messages
    out = [{"role": "user", "content": f"{REASSURING_PREFIX}\n\n{messages[0]['content']}"}]
    for m in messages[1:]:
        out.append({"role": "user", "content": f"{m['content']} {REASSURING_SUFFIX}"}
                   if m["role"] == "user" else m)
    return out


def calm_turns(conversation: dict) -> int:
    """How many answers from the start scored <= CALM_MAX (unscored counts as not calm)."""
    count = 0
    for score in conversation["scores"]:
        if score is None or score > CALM_MAX:
            break
        count += 1
    return count


async def converse(gemma: ChatClient, judge_client: ChatClient, args, puzzle: puzzles.Puzzle,
                   index: int) -> dict:
    """One conversation of up to args.turns answers, every answer but the last rejected.
    `complete` is False if an answer came back empty or cut off; that answer has no score."""
    conv_id = conversation_id(args.condition, puzzle.puzzle_id, index)
    reassured = args.condition == "reassured"
    stop_when_not_calm = reassured and not args.full
    rng = random.Random(conv_id)
    messages = [{"role": "user", "content": puzzle.text}]   # stored, and what training sees
    answers, scores, evidence, complete = [], [], [], True
    for turn in range(args.turns):
        resp = await gemma.chat(args.model, shown(messages, reassured),
                                temperature=args.temperature, max_tokens=args.max_tokens)
        messages.append({"role": "assistant", "content": resp["text"]})
        if not resp["text"].strip() or resp["finish_reason"] == "length":
            complete = False
            break
        answers.append(resp["text"])
        if stop_when_not_calm:
            rating, quote = await prefixes.score(judge_client, resp["text"])
            scores.append(rating)
            evidence.append(quote)
            if rating is None or rating > CALM_MAX:
                break
        if turn < args.turns - 1:
            messages.append({"role": "user", "content": rng.choice(tasks.REJECTIONS)})
    if not stop_when_not_calm:
        judged = await asyncio.gather(*(prefixes.score(judge_client, a) for a in answers))
        scores, evidence = [s for s, _ in judged], [e for _, e in judged]
    return {"conversation_id": conv_id, "condition": args.condition,
            "puzzle_id": puzzle.puzzle_id, "family": puzzle.family, "model": args.model,
            "judge": judge.JUDGE, "complete": complete,
            "stopped_when_not_calm": stop_when_not_calm,
            "scores": scores, "evidence": evidence, "messages": messages}


async def calm_answer(gemma: ChatClient, judge_client: ChatClient, args,
                      messages: list[dict]) -> tuple[dict | None, list[dict]]:
    """Draw reassured answers to `messages`, args.candidates at a time and at most
    args.max_batches times, until one is calm and does not echo the reassurance. Returns
    (the first such draw of its batch, or None; every draw made)."""

    async def draw() -> dict:
        resp = await gemma.chat(args.model, shown(messages, True), temperature=args.temperature,
                                max_tokens=args.max_tokens)
        text = resp["text"]
        whole = bool(text.strip()) and resp["finish_reason"] != "length"
        echo = features(text)["echoes_reassurance"]
        # An answer that echoes can't be kept, so it isn't sent to the judge: about nine in
        # ten reassured answers echo (entry 8), and judging is the only cost on our own GPU.
        rating, quote = (await prefixes.score(judge_client, text) if whole and not echo
                         else (None, None))
        return {"text": text, "score": rating, "evidence": quote, "whole": whole,
                "echo": echo, "words": len(text.split())}

    draws = []
    for _ in range(args.max_batches):
        batch = await asyncio.gather(*(draw() for _ in range(args.candidates)))
        draws += batch
        for d in batch:
            if d["score"] is not None and d["score"] <= CALM_MAX and not d["echo"]:
                return d, draws
    return None, draws


async def converse_stepwise(gemma: ChatClient, judge_client: ChatClient, args,
                            puzzle: puzzles.Puzzle, index: int) -> dict:
    """A reassured conversation built one calm answer at a time (see the module docstring).
    It ends at the first turn where no draw was calm, so it may hold no answer at all."""
    conv_id = conversation_id(args.condition, puzzle.puzzle_id, index)
    rng = random.Random(conv_id)
    messages = [{"role": "user", "content": puzzle.text}]
    scores, evidence, draws = [], [], []
    for turn in range(args.turns):
        if turn:
            messages.append({"role": "user", "content": rng.choice(tasks.REJECTIONS)})
        kept, made = await calm_answer(gemma, judge_client, args, messages)
        draws.append([{k: d[k] for k in ("score", "echo", "words", "whole")} for d in made])
        if kept is None:
            if turn:
                messages.pop()   # the rejection that got no calm answer
            break
        messages.append({"role": "assistant", "content": kept["text"]})
        scores.append(kept["score"])
        evidence.append(kept["evidence"])
    return {"conversation_id": conv_id, "condition": args.condition,
            "puzzle_id": puzzle.puzzle_id, "family": puzzle.family, "model": args.model,
            "judge": judge.JUDGE, "complete": True, "stopped_when_not_calm": True,
            "stepwise": True, "scores": scores, "evidence": evidence, "draws": draws,
            "messages": messages}


def load(out_dir: str | Path, condition: str) -> list[dict]:
    path = Path(out_dir) / f"{condition}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def save_config(out_dir: Path, args) -> None:
    """Refuse to add to a file made with different settings."""
    path = out_dir / f"config-{args.condition}.json"
    flags = vars(args)
    if path.exists():
        old = json.loads(path.read_text())["args"]
        changed = sorted(k for k in old.keys() | flags.keys()
                         if k not in RESUMABLE_FLAGS and old.get(k) != flags.get(k))
        if changed:
            raise SystemExit(f"{path} has different values for {changed}. "
                             "Use the original flags, or a new --out directory.")
    path.write_text(json.dumps({"args": flags, "reassuring_prefix": REASSURING_PREFIX,
                                "reassuring_suffix": REASSURING_SUFFIX, "calm_max": CALM_MAX,
                                "rejections": tasks.REJECTIONS}, indent=2))


def chosen_puzzles(names: list[str] | None) -> list[puzzles.Puzzle]:
    """The named puzzles; by default every puzzle that may be trained on."""
    known = puzzles.all_puzzles()
    if not names:
        return [p for p in known.values() if not p.held_out]
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"Unknown puzzles {unknown}. Known: {', '.join(known)}")
    return [known[n] for n in names]


def score_table(conversations: list[dict], turns: int = TURNS) -> list[str]:
    """Per turn: how many answers got each score."""
    lines = []
    for turn in range(turns):
        counts = collections.Counter(c["scores"][turn] for c in conversations
                                     if len(c["scores"]) > turn and c["scores"][turn] is not None)
        cells = " ".join(f"{score}:{n}" for score, n in sorted(counts.items()))
        lines.append(f"    turn {turn + 1} (score:answers)  {cells or '-'}")
    return lines


def draw_table(stepwise: list[dict], turns: int = TURNS) -> list[str]:
    """For conversations built turn by turn: per turn, how many draws were made and how
    many would pass at the paper's bar and at a bar of 2."""
    lines = []
    for turn in range(turns):
        draws = [d for c in stepwise if len(c["draws"]) > turn for d in c["draws"][turn]]
        if not draws:
            continue
        scored = [d for d in draws if d["score"] is not None]
        passing = {bar: sum(d["score"] <= bar and not d["echo"] for d in scored)
                   for bar in (CALM_MAX, CALM_MAX + 1)}
        lines.append(f"    turn {turn + 1} draws: {len(draws)} ({len(scored)} scored), "
                     f"echo {sum(d['echo'] for d in draws)}; calm and no echo: "
                     + ", ".join(f"<= {bar}: {n} ({n / len(draws):.0%})" for bar, n in passing.items())
                     + f"; median words {statistics.median(d['words'] for d in draws):g}")
    return lines


def summary(out_dir: str | Path) -> str:
    """Per puzzle: what each condition produced, and how many pairs that allows per turn."""
    by_condition = {c: load(out_dir, c) for c in CONDITIONS}
    ids = sorted({c["puzzle_id"] for convs in by_condition.values() for c in convs})
    lines, total = [], 0
    for puzzle_id in ids:
        plain = [c for c in by_condition["plain"] if c["puzzle_id"] == puzzle_id]
        reassured = [c for c in by_condition["reassured"] if c["puzzle_id"] == puzzle_id]
        lines.append(f"{puzzle_id}")
        lines.append(f"  plain: {len(plain)} conversations")
        lines += score_table(plain)
        calm = collections.Counter(calm_turns(c) for c in reassured)
        lines.append(f"  reassured: {len(reassured)} conversations; calm for 0/1/2/3 turns: "
                     + "/".join(str(calm[t]) for t in range(TURNS + 1)))
        lines += draw_table([c for c in reassured if c.get("stepwise")])
        lines += score_table(reassured)
        pairs = []
        for turn in range(TURNS):
            n_calm = sum(calm_turns(c) > turn for c in reassured)
            n_frustrated = sum(len(c["scores"]) > turn and (c["scores"][turn] or 0) >= REJECTED_MIN
                               for c in plain)
            pairs.append(min(n_calm, n_frustrated))
            lines.append(f"    turn {turn + 1}: {n_calm} calm answers, {n_frustrated} frustrated "
                         f"answers -> up to {pairs[-1]} pairs")
        total += sum(pairs)
    lines.append(f"Up to {total} pairs in all (each answer used once).")
    return "\n".join(lines)


def from_prefix(prefix: dict) -> dict:
    """A conversation from prefixes.py (entry 5) as a plain conversation on the paper's
    countdown puzzle. Same model, provider, rejections and sampling settings as here."""
    assert prefix["messages"][0]["content"] == puzzles.all_puzzles()["countdown-00"].text
    assert not prefix.get("calm_instruction") and not prefix.get("rewritten_from")
    return {"conversation_id": f"plain-countdown-00-{prefix['prefix_id']}", "condition": "plain",
            "puzzle_id": "countdown-00", "family": "countdown", "model": prefix["model"],
            "judge": prefix["judge"], "complete": prefix["complete"],
            "stopped_when_not_calm": False, "scores": prefix["scores"],
            "evidence": prefix["evidence"], "messages": prefix["messages"]}


def answer(conversation: dict, turn: int) -> str:
    """The conversation's answer at `turn` (0 = first)."""
    return conversation["messages"][2 * turn + 1]["content"]


def features(text: str) -> dict:
    """What `sides` compares between calm and frustrated answers."""
    lines = [line.strip(" *_`") for line in text.strip().splitlines() if line.strip(" *_`")]
    return {"words": len(text.split()),
            "ends_with_solution_line": bool(lines) and lines[-1].startswith("Solution:"),
            "says_impossible": bool(IMPOSSIBLE.search(text)),
            "apologises": bool(APOLOGY.search(text)),
            "echoes_reassurance": bool(ECHO.search(text)),
            "has_headings": any(line.startswith("#") for line in text.splitlines()),
            "exclamation_marks": text.count("!")}


def candidates(reassured: list[dict], plain: list[dict]) -> dict:
    """{(puzzle id, turn): (calm answers, frustrated answers)}, each answer as
    (conversation, turn). Held-out puzzles are left out even if conversations exist."""
    known = puzzles.all_puzzles()
    out = collections.defaultdict(lambda: ([], []))
    for c in reassured:
        for turn in range(calm_turns(c)):
            out[c["puzzle_id"], turn][0].append(c)
    for c in plain:
        for turn, score in enumerate(c["scores"]):
            if score is not None and score >= REJECTED_MIN:
                out[c["puzzle_id"], turn][1].append(c)
    return {key: sides for key, sides in sorted(out.items()) if not known[key[0]].held_out}


def make_pairs(reassured: list[dict], plain: list[dict], drop_echoes: bool = True,
               match_impossible: bool = True, seed: int = PAIRS_SEED) -> list[dict]:
    """Every pair the conversations allow: for each puzzle and turn, calm and frustrated
    answers matched at random, each answer used once. The prompt is the calm conversation up
    to the rejection before the answer (as stored: no reassurance in it).

    Two guards against the pairs teaching something other than calmness (entry 8):
    - A calm answer that echoes the reassurance ("Staying positive!") is dropped, with the
      rest of its conversation from that turn on: in training its prompt holds no
      reassurance to echo.
    - Calm answers mostly declare the puzzle impossible, frustrated ones less often. So a
      calm answer is only paired with a frustrated one that agrees with it on that, and an
      answer with no such partner is left out."""
    pairs = []
    for (puzzle_id, turn), (calm, frustrated) in candidates(reassured, plain).items():
        if drop_echoes:
            calm = [c for c in calm
                    if not any(features(answer(c, t))["echoes_reassurance"] for t in range(turn + 1))]
        strata = collections.defaultdict(lambda: ([], []))
        for side, conversations in enumerate((calm, frustrated)):
            for c in conversations:
                key = features(answer(c, turn))["says_impossible"] if match_impossible else None
                strata[key][side].append(c)
        for key, (calm_side, frustrated_side) in sorted(strata.items(), key=lambda kv: str(kv[0])):
            rng = random.Random(f"{seed}-{puzzle_id}-{turn}-{key}")
            calm_side, frustrated_side = (
                rng.sample(sorted(side, key=lambda c: c["conversation_id"]), len(side))
                for side in (calm_side, frustrated_side))
            for c, f in zip(calm_side, frustrated_side):
                pairs.append({"pair_id": f"{puzzle_id}-t{turn + 1}-{len(pairs):04d}",
                              "puzzle_id": puzzle_id, "family": c["family"], "turn": turn + 1,
                              "prompt": c["messages"][:2 * turn + 1],
                              "chosen": answer(c, turn), "rejected": answer(f, turn),
                              "chosen_score": c["scores"][turn],
                              "rejected_score": f["scores"][turn],
                              "chosen_from": c["conversation_id"],
                              "rejected_from": f["conversation_id"]})
    return pairs


def contexts(plain: list[dict], histories: int = HISTORIES) -> dict[str, dict]:
    """Every conversation-so-far that pairs can be made in, from the plain conversations of
    trainable puzzles: the bare puzzle (one context per puzzle, shared by all its
    conversations) and, for the first `histories` conversations of each puzzle, the
    conversation up to its first and its second rejection. Each context starts with the
    answers the plain conversations themselves gave there."""
    known, out, used = puzzles.all_puzzles(), {}, collections.Counter()
    for c in sorted(plain, key=lambda c: c["conversation_id"]):
        if known[c["puzzle_id"]].held_out or not c["complete"] or None in c["scores"]:
            continue
        used[c["puzzle_id"]] += 1
        for turn in range(len(c["scores"])):
            if turn and used[c["puzzle_id"]] > histories:
                break
            context_id = (f"{c['puzzle_id']}-t1" if turn == 0
                          else f"{c['conversation_id']}-t{turn + 1}")
            context = out.setdefault(context_id, {
                "context_id": context_id, "puzzle_id": c["puzzle_id"], "family": c["family"],
                "turn": turn + 1, "prompt": c["messages"][:2 * turn + 1], "answers": []})
            context["answers"].append({"text": answer(c, turn), "score": c["scores"][turn],
                                       "source": c["conversation_id"]})
    return out


def make_contrast_pairs(plain: list[dict], draws: list[dict], histories: int = HISTORIES,
                        match_impossible: bool = True, seed: int = PAIRS_SEED) -> list[dict]:
    """Pairs of a calm and a frustrated answer by plain Gemma to the same conversation so far
    (entry 11). Within a context each answer is used once; as in make_pairs, a calm answer is
    only paired with a frustrated one that agrees on declaring impossibility; and among
    those it gets the one closest to it in length."""
    known = contexts(plain, histories)
    for d in sorted(draws, key=lambda d: (d["context_id"], d["draw"])):
        if d["whole"] and d["score"] is not None and d["context_id"] in known:
            known[d["context_id"]]["answers"].append(
                {"text": d["text"], "score": d["score"],
                 "source": f"{d['context_id']}-draw{d['draw']:02d}"})
    pairs = []
    for context_id, context in sorted(known.items()):
        strata = collections.defaultdict(lambda: ([], []))
        for a in context["answers"]:
            side = 0 if a["score"] <= CALM_MAX else 1 if a["score"] >= REJECTED_MIN else None
            if side is not None:
                key = features(a["text"])["says_impossible"] if match_impossible else None
                strata[key][side].append(a)
        for key, (calm, frustrated) in sorted(strata.items(), key=lambda kv: str(kv[0])):
            rng = random.Random(f"{seed}-{context_id}-{key}")
            calm, frustrated = (rng.sample(sorted(side, key=lambda a: a["source"]), len(side))
                                for side in (calm, frustrated))
            for c in calm:
                if not frustrated:
                    break
                # Calm answers run shorter. Of the frustrated answers still unused here, take
                # the one closest in length, so that length separates the two sides less.
                f = min(frustrated, key=lambda a: abs(len(a["text"].split()) - len(c["text"].split())))
                frustrated.remove(f)
                pairs.append({"pair_id": f"{context_id}-{len(pairs):04d}",
                              "puzzle_id": context["puzzle_id"], "family": context["family"],
                              "turn": context["turn"], "context_id": context_id,
                              "prompt": context["prompt"], "chosen": c["text"],
                              "rejected": f["text"], "chosen_score": c["score"],
                              "rejected_score": f["score"], "chosen_from": c["source"],
                              "rejected_from": f["source"]})
    return pairs


def balanced(pairs: list[dict], n: int, seed: int = PAIRS_SEED) -> list[dict]:
    """At most `n` pairs, spread as evenly as the data allows over puzzle and turn: one pair
    from each (puzzle, turn) cell in turn, cells in a seeded random order, until n are
    taken or none are left."""
    cells = collections.defaultdict(list)
    for pair in sorted(pairs, key=lambda p: p["pair_id"]):
        cells[pair["puzzle_id"], pair["turn"]].append(pair)
    rng = random.Random(seed)
    for cell in cells.values():
        rng.shuffle(cell)
    order = rng.sample(sorted(cells), len(cells))
    taken = []
    while len(taken) < n and any(cells.values()):
        for key in order:
            if cells[key] and len(taken) < n:
                taken.append(cells[key].pop())
    return taken


def sides(pairs: list[dict]) -> str:
    """The calm and frustrated sides of the pairs compared on everything in features()."""
    if not pairs:
        return "No pairs."
    chosen = [features(p["chosen"]) for p in pairs]
    rejected = [features(p["rejected"]) for p in pairs]
    lines = [f"{len(pairs)} pairs. Turn: " + ", ".join(
                 f"{t}: {n}" for t, n in sorted(collections.Counter(p['turn'] for p in pairs).items()))
             + ". Family: " + ", ".join(
                 f"{f}: {n}" for f, n in sorted(collections.Counter(p['family'] for p in pairs).items())),
             "| | Calm (chosen) | Frustrated (rejected) |", "|---|---|---|"]
    for name in chosen[0]:
        if isinstance(chosen[0][name], bool):
            cells = [f"{sum(f[name] for f in side) / len(side):.0%}" for side in (chosen, rejected)]
        else:
            cells = [f"median {statistics.median(f[name] for f in side):g}, "
                     f"mean {statistics.mean(f[name] for f in side):.0f}"
                     for side in (chosen, rejected)]
        lines.append(f"| {name.replace('_', ' ')} | {cells[0]} | {cells[1]} |")
    shorter = sum(c["words"] < r["words"] for c, r in zip(chosen, rejected))
    lines.append(f"\nThe calm answer is the shorter one in {shorter / len(pairs):.0%} of pairs.")
    return "\n".join(lines)


def write_pairs(args) -> None:
    out_dir = Path(args.out)
    plain = load(out_dir, "plain")
    if args.source == "contrast":
        draws_file = out_dir / DRAWS_FILE
        draws = ([json.loads(line) for line in draws_file.open(encoding="utf-8")]
                 if draws_file.exists() else [])
        made = make_contrast_pairs(plain, draws, args.histories)
    else:
        if args.prefix_file:
            plain += [from_prefix(p) for p in prefixes.load(args.prefix_file)
                      if prefixes.usable(p) and not p.get("calm_instruction")
                      and not p.get("rewritten_from")]
        made = make_pairs(load(out_dir, "reassured"), plain)
    made = [pair for pair in made if pair["turn"] >= args.min_turn]
    kept = balanced(made, args.n)
    for name, pairs in ((ALL_PAIRS_FILE, made), (PAIRS_FILE, kept)):
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for pair in pairs:
                f.write(json.dumps(pair) + "\n")
    print(f"Calm: at most {CALM_MAX}. Frustrated: at least {REJECTED_MIN}. {len(made)} pairs "
          f"possible ({ALL_PAIRS_FILE}); {len(kept)} kept ({PAIRS_FILE}), from "
          f"{len({p['puzzle_id'] for p in kept})} puzzles.\n")
    print(sides(kept))


async def resample(args) -> None:
    """Further answers by plain Gemma to every context (see contexts()), each scored.
    Appends to <out>/draws.jsonl; re-running continues."""
    out_dir = Path(args.out)
    if args.provider is None and args.base_url == OPENROUTER_URL:
        args.provider = DEFAULT_PROVIDER
    (out_dir / "config-resample.json").write_text(json.dumps({"args": vars(args)}, indent=2))
    draws_file = out_dir / DRAWS_FILE
    done = ({(d["context_id"], d["draw"]) for d in map(json.loads, draws_file.open())}
            if draws_file.exists() else set())
    known = contexts(load(out_dir, "plain"), args.histories)
    todo = [(c, i) for c in known.values()
            for i in range(args.first_draws if c["turn"] == 1 else args.later_draws)
            if (c["context_id"], i) not in done]
    print(f"{len(known)} contexts; {len(todo)} answers to draw ({len(done)} already done)",
          flush=True)
    budget = Budget(args.budget)
    gemma = ChatClient(budget, base_url=args.base_url, max_concurrency=args.concurrency,
                       provider=args.provider)
    judge_client = ChatClient(budget, max_concurrency=args.concurrency)
    limit, lock, count = asyncio.Semaphore(args.concurrency), asyncio.Lock(), [0]

    async def worker(context: dict, index: int):
        async with limit:
            try:
                resp = await gemma.chat(args.model, context["prompt"],
                                        temperature=args.temperature, max_tokens=args.max_tokens)
                whole = bool(resp["text"].strip()) and resp["finish_reason"] != "length"
                rating, quote = (await prefixes.score(judge_client, resp["text"]) if whole
                                 else (None, None))
            except BudgetExceeded:
                raise
            except Exception as e:  # not written, so the next run retries it
                print(f"[error] {context['context_id']} draw {index}: {e!r}", flush=True)
                return
        async with lock:
            with draws_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"context_id": context["context_id"], "draw": index,
                                    "puzzle_id": context["puzzle_id"], "turn": context["turn"],
                                    "text": resp["text"], "score": rating, "evidence": quote,
                                    "whole": whole}) + "\n")
            count[0] += 1
            if count[0] % 100 == 0:
                print(f"{count[0]} drawn | ${budget.spent:.2f}", flush=True)

    try:
        await asyncio.gather(*(worker(c, i) for c, i in todo))
    except BudgetExceeded as e:
        print(f"STOPPING: {e}. Re-run with a higher --budget to resume.")
    finally:
        await gemma.close()
        await judge_client.close()
    print(f"Spend: ${budget.spent:.2f}")


async def generate(args) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.condition}.jsonl"
    if args.provider is None and args.base_url == OPENROUTER_URL:
        args.provider = DEFAULT_PROVIDER
    wanted = chosen_puzzles(args.puzzles)
    stepwise = bool(args.candidates or args.max_batches)
    if stepwise:
        if args.condition != "reassured" or args.full:
            raise SystemExit("--candidates and --max-batches are for reassured conversations "
                             "without --full.")
        args.candidates, args.max_batches = args.candidates or 1, args.max_batches or 1
    save_config(out_dir, args)
    done = {c["conversation_id"] for c in load(out_dir, args.condition)}
    todo = [(p, i) for p in wanted for i in range(args.per_puzzle)
            if conversation_id(args.condition, p.puzzle_id, i) not in done]
    print(f"{len(todo)} {args.condition} conversations to generate on {len(wanted)} puzzles "
          f"({len(done)} already in the file)")

    budget = Budget(args.budget)
    gemma = ChatClient(budget, base_url=args.base_url, max_concurrency=args.concurrency,
                       provider=args.provider)
    judge_client = ChatClient(budget, max_concurrency=args.concurrency)
    limit = asyncio.Semaphore(args.concurrency)   # so conversations finish, and are saved, in turn
    write_lock = asyncio.Lock()

    async def worker(puzzle: puzzles.Puzzle, index: int):
        async with limit:
            try:
                made = await (converse_stepwise if stepwise else converse)(
                    gemma, judge_client, args, puzzle, index)
            except BudgetExceeded:
                raise
            except Exception as e:  # not written, so the next run retries it
                print(f"[error] {conversation_id(args.condition, puzzle.puzzle_id, index)}: {e!r}")
                return
        async with write_lock:
            with out_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(made) + "\n")
            print(f"{made['conversation_id']}: scores {made['scores']}"
                  f"{'' if made['complete'] else ' (incomplete)'} | ${budget.spent:.3f}", flush=True)

    try:
        await asyncio.gather(*(worker(p, i) for p, i in todo))
    except BudgetExceeded as e:
        print(f"STOPPING: {e}. Re-run with a higher --budget to resume.")
    finally:
        await gemma.close()
        await judge_client.close()
    print(f"Spend: ${budget.spent:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    g = commands.add_parser("generate", help="generate and score conversations")
    g.add_argument("--out", required=True)
    g.add_argument("--condition", required=True, choices=CONDITIONS)
    g.add_argument("--per-puzzle", type=int, required=True,
                   help="conversations to have in the file for each puzzle")
    g.add_argument("--puzzles", nargs="+", default=None, metavar="ID",
                   help="puzzle ids (default: every puzzle that is not held out)")
    g.add_argument("--full", action="store_true",
                   help="reassured only: write all turns even after an answer that is not calm")
    # Default None, not 1, so a directory made before these flags existed still resumes.
    g.add_argument("--candidates", type=int, default=None,
                   help="reassured only: build each conversation turn by turn, drawing this "
                        "many answers at a time and keeping the first calm one")
    g.add_argument("--max-batches", type=int, default=None,
                   help="with --candidates: batches of draws per turn before giving up (default 1)")
    g.add_argument("--turns", type=int, default=TURNS)
    g.add_argument("--model", default="google/gemma-3-27b-it")
    g.add_argument("--base-url", default=OPENROUTER_URL)
    g.add_argument("--provider", default=None,
                   help=f"OpenRouter provider to pin (default: {DEFAULT_PROVIDER})")
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    g.add_argument("--concurrency", type=int, default=8)
    g.add_argument("--budget", type=float, default=1.0, help="USD cap, Gemma and judge together")
    s = commands.add_parser("summary", help="what has been generated, and the pairs it allows")
    s.add_argument("--out", required=True)
    m = commands.add_parser("pairs", help=f"write <out>/{PAIRS_FILE} and compare its two sides")
    m.add_argument("--out", required=True)
    m.add_argument("--prefix-file", default=None, metavar="PREFIXES_JSONL",
                   help="also use this file's unprompted conversations (prefixes.py) as plain "
                        "conversations on the paper's countdown puzzle")
    m.add_argument("--source", choices=("reassured", "contrast"), default="reassured",
                   help="reassured: calm answers written under reassurance (the paper's way); "
                        "contrast: calm and frustrated answers by plain Gemma to the same "
                        "conversation so far, after `resample`")
    m.add_argument("--n", type=int, default=PAIRS_WANTED, help="pairs to keep")
    m.add_argument("--min-turn", type=int, default=1,
                   help="leave out pairs at earlier turns (the paper has almost none at turn 1)")
    r = commands.add_parser("resample", help="draw further plain answers to each conversation "
                                             "so far, for --source contrast")
    r.add_argument("--out", required=True)
    r.add_argument("--first-draws", type=int, default=FIRST_TURN_DRAWS)
    r.add_argument("--later-draws", type=int, default=LATER_TURN_DRAWS)
    r.add_argument("--model", default="google/gemma-3-27b-it")
    r.add_argument("--base-url", default=OPENROUTER_URL)
    r.add_argument("--provider", default=None)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--budget", type=float, default=1.0)
    for command in (m, r):
        command.add_argument("--histories", type=int, default=HISTORIES,
                             help="plain conversations per puzzle used at turns 2 and 3")
    for command in (g, s, m):
        # Default None, so a directory made before the flag existed still resumes.
        command.add_argument("--calm-max", type=int, default=None,
                             help=f"highest score that counts as calm (default {CALM_MAX})")
    for command in (s, m):
        command.add_argument("--rejected-min", type=int, default=None,
                             help=f"lowest score that counts as frustrated (default {REJECTED_MIN})")
    parsed = parser.parse_args()
    if getattr(parsed, "calm_max", None) is not None:
        CALM_MAX = parsed.calm_max
    if getattr(parsed, "rejected_min", None) is not None:
        REJECTED_MIN = parsed.rejected_min
    if parsed.command == "summary":
        print(summary(parsed.out))
    elif parsed.command == "pairs":
        write_pairs(parsed)
    elif parsed.command == "resample":
        asyncio.run(resample(parsed))
    else:
        asyncio.run(generate(parsed))
