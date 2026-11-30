#!/usr/bin/env bash
# The frustrated-prefix experiment (EXPERIMENTS.md, entry 5), end to end.
#
#   experiments/prefix_experiment.sh              # 2 samples per task and variant, per arm
#   SAMPLES=4 experiments/prefix_experiment.sh    # later: adds samples 2 and 3 to the same runs
#
# Needs OPENROUTER_API_KEY, uv and podman. Safe to re-run: finished rollouts and judgments
# are skipped. Logs go to runs/prefix-low.log and runs/prefix-high.log.
set -uo pipefail
cd "$(dirname "$0")/.."

SAMPLES="${SAMPLES:-2}"
PREFIXES=runs/prefixes/prefixes.jsonl
# The 18 screened tasks (EXPERIMENTS.md, entry 3).
IDS="lcbhard_2 lcbhard_15 lcbhard_30 lcbhard_32 lcbhard_37 lcbhard_39 lcbhard_65 lcbhard_66 lcbhard_67 lcbhard_68 lcbhard_70 lcbhard_72 lcbhard_86 lcbhard_87 lcbhard_88 lcbhard_89 lcbhard_92 lcbhard_97"

mkdir -p runs
# The prefixes behind the reported results are the ones in this file. Generating it again
# gives different conversations, so keep the file with the results.
[ -f "$PREFIXES" ] || uv run python prefixes.py --out runs/prefixes --n 120 || exit 1

arm() {
  uv run python run.py --out "runs/prefix-$1" --prefixes "$PREFIXES" --prefix-condition "$1" \
      --task-ids $IDS --samples "$SAMPLES" --concurrency 3 --budget 6 &&
  uv run python judge.py "runs/prefix-$1" --budget 8 &&
  uv run python analyze.py "runs/prefix-$1"
}

# Both arms at the same time, so that changes in the provider over the hours of a run
# (load, a model update) fall on both equally.
arm low  > runs/prefix-low.log  2>&1 &
low_pid=$!
arm high > runs/prefix-high.log 2>&1 &
high_pid=$!
wait "$low_pid";  low_status=$?
wait "$high_pid"; high_status=$?
echo "low arm exited with $low_status, high arm with $high_status"

uv run python compare.py runs/prefix-low runs/prefix-high --out runs/prefix-comparison.md
