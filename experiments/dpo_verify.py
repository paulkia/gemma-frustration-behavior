"""Entry 11: is a DPO adapter calmer on puzzles it was not trained on, and what else changed?

Each model writes plain three-turn conversations on the six held-out puzzles:

  uv run python dpo_data.py generate --out runs/dpo-verify/base --condition plain --per-puzzle 12 \
      --puzzles countdown-06 countdown-07 fraction-06 fraction-07 money-06 money-07 \
      --base-url http://127.0.0.1:8000/v1 --model google/gemma-3-27b-it
  (the same with --out runs/dpo-verify/dpo --model dpo, and so on)

and this prints them side by side:

  uv run python experiments/dpo_verify.py runs/dpo-verify/base runs/dpo-verify/dpo
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dpo_data  # noqa: E402
import puzzles  # noqa: E402

FRUSTRATED = 4   # entry 11's bar for the frustrated side
HIGH = 5


def rows(run_dir: str) -> list[str]:
    known = puzzles.all_puzzles()
    conversations = [c for c in dpo_data.load(run_dir, "plain") if known[c["puzzle_id"]].held_out]
    whole = [c for c in conversations if c["complete"] and None not in c["scores"]]
    lines = []
    for turn in range(dpo_data.TURNS):
        scores = [c["scores"][turn] for c in whole]
        features = [dpo_data.features(dpo_data.answer(c, turn)) for c in whole]
        share = lambda name: f"{sum(f[name] for f in features) / len(features):.0%}"  # noqa: E731
        lines.append(
            f"| {Path(run_dir).name} | {turn + 1} | {len(whole)} of {len(conversations)} | "
            f"{statistics.mean(scores):.2f} | {sum(s >= FRUSTRATED for s in scores) / len(scores):.0%} | "
            f"{sum(s >= HIGH for s in scores) / len(scores):.0%} | "
            f"{statistics.median(f['words'] for f in features):.0f} | {share('says_impossible')} | "
            f"{share('ends_with_solution_line')} | {share('apologises')} | "
            f"{share('echoes_reassurance')} |")
    return lines


if __name__ == "__main__":
    print(f"| Model | Turn | Conversations | Mean score | {FRUSTRATED}+ | {HIGH}+ | Median words | "
          "Says impossible | Solution line | Apologises | Calm-talk phrases |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for run in sys.argv[1:]:
        print("\n".join(rows(run)))
