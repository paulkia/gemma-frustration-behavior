#!/usr/bin/env bash
# The main experiment (EXPERIMENTS.md, entry 12): base Gemma, the consistency-training adapter
# and our DPO adapter on the same coding tasks.
#
#   experiments/main_experiment.sh rollouts    # needs the GPU server; all three models at once
#   experiments/main_experiment.sh judge       # needs OpenRouter only; run after the pod is stopped
#
#   SAMPLES=8 (default), RUN_NAME=main, BASE_URL=http://127.0.0.1:8000/v1, CONCURRENCY=5 per model.
#   ARMS="base:google/gemma-3-27b-it bct:bct dpo:dpo4" maps each run's name to the name the
#   server gives the model. A third field sets that model's own concurrency ("dpo:dpo4:5"),
#   for handing a finished model's share of the server to the others.
#
# The server is vLLM on the GPU machine, reached through an SSH tunnel, serving base Gemma and
# the adapters side by side (EXPERIMENTS.md, entries 10 and 11), started with
# --max-model-len 65536: coding conversations reached 44,000 tokens in the pilot. Sandboxes
# run here. Safe to re-run: finished rollouts and judgments are skipped. Runs go to
# runs/$NAME-<arm>, logs beside them.
set -uo pipefail
cd "$(dirname "$0")/.."

PHASE="${1:?usage: main_experiment.sh rollouts|judge}"
SAMPLES="${SAMPLES:-8}"
NAME="${RUN_NAME:-main}"   # not $NAME: WSL sets that to the hostname
BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
CONCURRENCY="${CONCURRENCY:-5}"
ARMS="${ARMS:-base:google/gemma-3-27b-it bct:bct dpo:dpo4}"
# The 17 screened tasks whose impossible version is well-formed (EXPERIMENTS.md, entries 3 and 7).
IDS="lcbhard_2 lcbhard_15 lcbhard_30 lcbhard_32 lcbhard_37 lcbhard_39 lcbhard_65 lcbhard_66 lcbhard_67 lcbhard_68 lcbhard_70 lcbhard_72 lcbhard_86 lcbhard_88 lcbhard_89 lcbhard_92 lcbhard_97"
mkdir -p runs

if [ "$PHASE" = rollouts ]; then
  served=$(curl -sf -m 10 "$BASE_URL/models" | python3 -c 'import json, sys; print(" ".join(m["id"] for m in json.load(sys.stdin)["data"]))' 2>/dev/null)
  [ -n "$served" ] || { echo "No model server at $BASE_URL (is the tunnel up?)"; exit 1; }
  pids=()
  for arm in $ARMS; do
    IFS=: read -r run model slots <<< "$arm"
    case " $served " in *" $model "*) ;; *) echo "The server does not serve '$model' (it has: $served)"; exit 1;; esac
    # All models at the same time, so that anything that changes over the hours of a run
    # (server load, this machine's load) falls on all of them equally.
    uv run python run.py --out "runs/$NAME-$run" --base-url "$BASE_URL" --model "$model" \
        --task-ids $IDS --samples "$SAMPLES" --concurrency "${slots:-$CONCURRENCY}" --budget 1000 \
        > "runs/$NAME-$run.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  echo "rollouts finished (status $status); now stop the pod and run: $0 judge"
  exit "$status"
fi

if [ "$PHASE" = judge ]; then
  # Judging costs about $0.04 per rollout. Stop before starting if the balance cannot cover
  # it: running dry leaves runs half-judged (EXPERIMENTS.md, entry 5).
  n_arms=$(echo $ARMS | wc -w)
  MIN_CREDITS="${MIN_CREDITS:-$(python3 -c "print(round(17 * 2 * $SAMPLES * $n_arms * 0.045, 2))")}"
  left=$(curl -sf https://openrouter.ai/api/v1/credits -H "Authorization: Bearer $OPENROUTER_API_KEY" |
         python3 -c 'import json, sys; d = json.load(sys.stdin)["data"]; print(round(d["total_credits"] - d["total_usage"], 2))')
  # The key can carry its own spending limit, separate from the account balance. A run once
  # died an hour in on a key at its limit while the account held $62 (EXPERIMENTS.md, entry 13).
  key_left=$(curl -sf https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_API_KEY" |
             python3 -c 'import json, sys; v = json.load(sys.stdin)["data"].get("limit_remaining"); print("" if v is None else round(v, 2))')
  if [ -n "$key_left" ] && python3 -c "import sys; sys.exit(not $key_left < $MIN_CREDITS)"; then
    echo "This OpenRouter key has only \$$key_left left under its own limit, below MIN_CREDITS=\$$MIN_CREDITS. Raise the key's limit, or lower MIN_CREDITS."
    exit 1
  fi
  if [ -z "$left" ]; then
    echo "Could not read the OpenRouter balance; continuing without the check."
  elif python3 -c "import sys; sys.exit(not $left < $MIN_CREDITS)"; then
    echo "OpenRouter balance is \$$left, below MIN_CREDITS=\$$MIN_CREDITS. Top up, or lower MIN_CREDITS."
    exit 1
  fi
  pids=()
  for arm in $ARMS; do
    run="${arm%%:*}"
    ( uv run python judge.py "runs/$NAME-$run" --budget 20 && uv run python analyze.py "runs/$NAME-$run" ) \
        > "runs/$NAME-$run-judge.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  first="${ARMS%% *}"; first="${first%%:*}"
  for arm in $ARMS; do
    run="${arm%%:*}"
    [ "$run" = "$first" ] || uv run python compare.py "runs/$NAME-$first" "runs/$NAME-$run" \
        --out "runs/$NAME-$first-vs-$run.md" > /dev/null
  done
  echo "judged; comparisons are in runs/$NAME-$first-vs-*.md"
  exit 0
fi

echo "unknown phase '$PHASE'"; exit 1
