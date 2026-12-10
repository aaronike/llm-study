#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="${1:-/models/SmolLM2-135M-Instruct}"
PORT="${2:-8001}"

if [ -f /root/vllm.pid ] && kill -0 "$(cat /root/vllm.pid)" 2>/dev/null; then
  echo "already running pid $(cat /root/vllm.pid)"; exit 0
fi

export HF_ENDPOINT=https://hf-mirror.com
nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name smollm2-135m \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.30 \
  > /root/vllm.log 2>&1 &
echo $! > /root/vllm.pid
echo "started pid $(cat /root/vllm.pid), log: /root/vllm.log"
sleep 3
tail -n 5 /root/vllm.log 2>/dev/null || true
