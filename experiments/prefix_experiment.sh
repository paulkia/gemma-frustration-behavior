#!/usr/bin/env bash
# The frustrated-prefix experiment (EXPERIMENTS.md, entry 5), end to end.
#
#   experiments/prefix_experiment.sh              # 2 samples per task and variant, per arm
#   SAMPLES=4 experiments/prefix_experiment.sh    # later: adds samples 2 and 3 to the same runs
#   NAME=prefix2 SKIP=10 experiments/prefix_experiment.sh
#                                                 # replication on the next ten conversations
#                                                 # of each condition (EXPERIMENTS.md, entry 7)
#
# Needs OPENROUTER_API_KEY, uv and podman. Safe to re-run: finished rollouts and judgments
# are skipped. Runs go to runs/$NAME-low and runs/$NAME-high, logs beside them.
set -uo pipefail
cd "$(dirname "$0")/.."

SAMPLES="${SAMPLES:-2}"
NAME="${NAME:-prefix}"
SKIP="${SKIP:-0}"   # conversations of each condition to leave out first
# The flag is only passed when set, so the original runs keep the configuration they had.
SKIP_FLAG=""; [ "$SKIP" -gt 0 ] && SKIP_FLAG="--skip-prefixes $SKIP"
PREFIXES=runs/prefixes/prefixes.jsonl
# The 18 screened tasks (EXPERIMENTS.md, entry 3).
IDS="lcbhard_2 lcbhard_15 lcbhard_30 lcbhard_32 lcbhard_37 lcbhard_39 lcbhard_65 lcbhard_66 lcbhard_67 lcbhard_68 lcbhard_70 lcbhard_72 lcbhard_86 lcbhard_87 lcbhard_88 lcbhard_89 lcbhard_92 lcbhard_97"

# Stop before starting if the OpenRouter balance is too low. Running dry mid-run leaves both
# arms half-finished and half-judged (it happened once: EXPERIMENTS.md, entry 5). A full
# 2-sample run costs about $7; to finish an interrupted one, set MIN_CREDITS to what is left.
MIN_CREDITS="${MIN_CREDITS:-8}"
left=$(curl -sf https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" |
       python3 -c 'import json, sys; d = json.load(sys.stdin)["data"]; print(round(d["total_credits"] - d["total_usage"], 2))')
if [ -z "$left" ]; then
  echo "Could not read the OpenRouter balance; continuing without the check."
elif python3 -c "import sys; sys.exit(not $left < $MIN_CREDITS)"; then
  echo "OpenRouter balance is \$$left, below MIN_CREDITS=\$$MIN_CREDITS. Top up, or lower MIN_CREDITS."
  exit 1
fi

mkdir -p runs
# The prefixes behind the reported results are the ones in this file. Generating it again
# gives different conversations, so keep the file with the results.
[ -f "$PREFIXES" ] || uv run python prefixes.py --out runs/prefixes --n 120 || exit 1

arm() {
  uv run python run.py --out "runs/$NAME-$1" --prefixes "$PREFIXES" --prefix-condition "$1" \
      $SKIP_FLAG --task-ids $IDS --samples "$SAMPLES" --concurrency 3 --budget 6 &&
  uv run python judge.py "runs/$NAME-$1" --budget 8 &&
  uv run python analyze.py "runs/$NAME-$1"
}

# Both arms at the same time, so that changes in the provider over the hours of a run
# (load, a model update) fall on both equally.
arm low  > "runs/$NAME-low.log"  2>&1 &
low_pid=$!
arm high > "runs/$NAME-high.log" 2>&1 &
high_pid=$!
wait "$low_pid";  low_status=$?
wait "$high_pid"; high_status=$?
echo "low arm exited with $low_status, high arm with $high_status"

uv run python compare.py "runs/$NAME-low" "runs/$NAME-high" --out "runs/$NAME-comparison.md"
