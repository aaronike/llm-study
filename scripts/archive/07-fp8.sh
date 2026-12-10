#!/usr/bin/env bash
set -euo pipefail
MODEL_DIR="${1:-/models/SmolLM2-135M-Instruct}"
PORT="${2:-8002}"

nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name smollm2-135m-fp8 \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.15 \
  --quantization fp8 \
  > /root/vllm-fp8.log 2>&1 &
echo $! > /root/vllm-fp8.pid
echo "fp8 instance pid $(cat /root/vllm-fp8.pid) on :$PORT"
sleep 3
tail -n 8 /root/vllm-fp8.log
