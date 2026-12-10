#!/usr/bin/env bash
# Run ON the GPU machine to (re)install vLLM and serve base Gemma with the adapters:
#
#   ssh -p PORT root@HOST 'bash -s' < experiments/pod_setup.sh
#   ssh -p PORT root@HOST 'LORA_MODULES="ablate=/workspace/adapters/ablate-frustration" MAX_RANK=1 bash -s' < experiments/pod_setup.sh
#
# Expects the network volume at /workspace with the model already downloaded under
# /workspace/hf and the adapters under /workspace/adapters (EXPERIMENTS.md, entries 10, 11).
# The model is read from the volume only (HF_HUB_OFFLINE), so no Hugging Face token is needed.
# The server listens on localhost:8000; reach it from the harness through an SSH tunnel:
#
#   ssh -f -N -L 8000:127.0.0.1:8000 -p PORT root@HOST
set -euo pipefail
mkdir -p /workspace/logs
if [ ! -x /root/vllm/bin/vllm ]; then
  uv venv /root/vllm --python 3.12 > /workspace/logs/install.log 2>&1
  VIRTUAL_ENV=/root/vllm uv pip install vllm==0.34.0 >> /workspace/logs/install.log 2>&1
fi
# Adapters to serve, as "name=path ..."; override with LORA_MODULES=... before "bash -s".
LORA_MODULES="${LORA_MODULES:-bct=/workspace/adapters/bct-frustration-text-only dpo4=/workspace/adapters/dpo-contrast-step4}"
MAX_RANK="${MAX_RANK:-64}"
cat > /workspace/serve.sh <<'SH'
#!/usr/bin/env bash
# Base Gemma 3 27B in bfloat16 with the adapters named in LORA_MODULES ("name=path ...").
# --generation-config vllm: plain temperature sampling. --max-model-len 65536: coding
# conversations reach 44,000 tokens. Load only the adapters a session needs: each one
# takes memory away from open conversations (EXPERIMENTS.md, entry 12).
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
exec /root/vllm/bin/vllm serve google/gemma-3-27b-it --dtype bfloat16 --max-model-len 65536 \
    --enable-lora --max-lora-rank MAX_RANK --max-loras N_LORAS \
    --lora-modules LORA_MODULES \
    --generation-config vllm --limit-mm-per-prompt '{"image":0}' \
    --gpu-memory-utilization 0.95 --host 127.0.0.1 --port 8000
SH
sed -i "s|LORA_MODULES|$LORA_MODULES|; s|N_LORAS|$(echo $LORA_MODULES | wc -w)|; s|MAX_RANK|$MAX_RANK|" /workspace/serve.sh
chmod +x /workspace/serve.sh
tmux kill-session -t vllm 2>/dev/null || true
tmux new-session -d -s vllm '/workspace/serve.sh > /workspace/logs/vllm.log 2>&1'
for i in $(seq 1 90); do
  sleep 10
  if curl -s -m 3 localhost:8000/v1/models > /dev/null 2>&1; then
    echo "server ready after $((i * 10))s:"
    curl -s localhost:8000/v1/models | /root/vllm/bin/python -c 'import json, sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'
    exit 0
  fi
  tmux has-session -t vllm 2>/dev/null || { echo "server exited:"; tail -n 20 /workspace/logs/vllm.log; exit 1; }
done
echo "server not ready after 15 minutes"; tail -n 20 /workspace/logs/vllm.log; exit 1
