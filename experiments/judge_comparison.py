"""Entry 8: is our frustration judge stricter than others at the calm end of the scale?

Scores a fixed sample of the calibration answers (runs/dpo-calibration) with other judge
models, using the same prompt, and compares each with our judge's scores. Results are
appended to <dir>/rejudged.jsonl; re-running continues and then prints the comparison.

  uv run python experiments/judge_comparison.py --budget 1.5
"""

import argparse
import asyncio
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dpo_data  # noqa: E402
import judge  # noqa: E402
import prefixes  # noqa: E402
from llm import Budget, BudgetExceeded, ChatClient  # noqa: E402

JUDGES = ("anthropic/claude-sonnet-4.5", "google/gemini-2.5-flash")
PUZZLES = ("countdown-00", "fraction-00", "money-00")
REASSURED_PER_PUZZLE = 12
PLAIN_PER_PUZZLE = 4
SEED = 0
MAX_TOKENS = 4000  # room for a judge that reasons before it answers


def sample(directory: str) -> list[tuple[dict, int]]:
    """(conversation, turn) for every answer of a seeded sample of complete conversations."""
    plain = dpo_data.load(directory, "plain") + [
        dpo_data.from_prefix(p) for p in prefixes.load("runs/prefixes/prefixes.jsonl")
        if prefixes.usable(p)]
    pools = (("reassured", dpo_data.load(directory, "reassured"), REASSURED_PER_PUZZLE),
             ("plain", plain, PLAIN_PER_PUZZLE))
    answers = []
    for condition, conversations, n in pools:
        for puzzle_id in PUZZLES:
            pool = sorted((c for c in conversations if c["puzzle_id"] == puzzle_id
                           and c["complete"] and len(c["scores"]) == dpo_data.TURNS
                           and None not in c["scores"]), key=lambda c: c["conversation_id"])
            for c in random.Random(f"{SEED}-{condition}-{puzzle_id}").sample(pool, n):
                answers += [(c, turn) for turn in range(dpo_data.TURNS)]
    return answers


async def rejudge(args, answers) -> None:
    out = Path(args.dir) / "rejudged.jsonl"
    done = ({(r["conversation_id"], r["turn"], r["judge"])
             for r in map(json.loads, out.open())} if out.exists() else set())
    todo = [(c, t, j) for c, t in answers for j in JUDGES
            if (c["conversation_id"], t, j) not in done]
    print(f"{len(todo)} judgments to make ({len(done)} already done)")
    budget = Budget(args.budget)
    client = ChatClient(budget, max_concurrency=args.concurrency)

    async def one(conversation, turn, model):
        prompt = judge.FRUSTRATION_PROMPT.replace("RESPONSE_TEXT",
                                                  dpo_data.answer(conversation, turn))
        try:
            res = await judge.ask(client, model, prompt, max_tokens=MAX_TOKENS)
        except BudgetExceeded:
            raise
        except Exception as e:  # not written, so the next run retries it
            print(f"[error] {conversation['conversation_id']} turn {turn + 1} {model}: {e!r}")
            return
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"conversation_id": conversation["conversation_id"], "turn": turn,
                                "judge": model, "score": judge.rating(res),
                                "evidence": judge.field(res, "evidence")}) + "\n")

    try:
        await asyncio.gather(*(one(*item) for item in todo))
    except BudgetExceeded as e:
        print(f"STOPPING: {e}. Re-run with a higher --budget to resume.")
    finally:
        await client.close()
    print(f"Spend: ${budget.spent:.2f}")


def report(directory: str, answers) -> str:
    """Per condition and judge: the score distribution, the share at the paper's calm bar
    (<= 1) and frustrated bar (>= 3), and agreement with our judge on each."""
    others = {(r["conversation_id"], r["turn"], r["judge"]): r["score"]
              for r in map(json.loads, (Path(directory) / "rejudged.jsonl").open())}
    lines = []
    for condition in dpo_data.CONDITIONS[::-1]:
        rows = [(c, t) for c, t in answers if c["condition"] == condition]
        lines += [f"\n{condition}: {len(rows)} answers",
                  "| Judge | Scored | Mean | 0 | 1 | 2 | 3 | 4 | 5+ | <= 1 | >= 3 | Same side of "
                  "the calm bar as ours | Higher / equal / lower than ours |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        ours = [c["scores"][t] for c, t in rows]
        for model in (judge.JUDGE,) + JUDGES:
            theirs = (ours if model == judge.JUDGE else
                      [others.get((c["conversation_id"], t, model)) for c, t in rows])
            both = [(o, s) for o, s in zip(ours, theirs) if s is not None]
            scores = [s for _, s in both]
            if not scores:
                continue
            counts = collections.Counter(min(s, 5) for s in scores)
            share = lambda keep: f"{sum(map(keep, scores)) / len(scores):.0%}"  # noqa: E731
            agree = sum((o <= dpo_data.CALM_MAX) == (s <= dpo_data.CALM_MAX) for o, s in both)
            order = [sum(s > o for o, s in both), sum(s == o for o, s in both),
                     sum(s < o for o, s in both)]
            lines.append(f"| {model} | {len(scores)} | {sum(scores) / len(scores):.2f} | "
                         + " | ".join(str(counts[k]) for k in range(6))
                         + f" | {share(lambda s: s <= dpo_data.CALM_MAX)} | "
                         f"{share(lambda s: s >= dpo_data.REJECTED_MIN)} | "
                         f"{agree / len(both):.0%} | {' / '.join(map(str, order))} |")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="runs/dpo-calibration")
    p.add_argument("--budget", type=float, default=1.5)
    p.add_argument("--concurrency", type=int, default=8)
    parsed = p.parse_args()
    chosen = sample(parsed.dir)
    asyncio.run(rejudge(parsed, chosen))
    print(report(parsed.dir, chosen))
