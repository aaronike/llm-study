#!/usr/bin/env bash
# 用 FP8 在线量化把 18GB 的 Qwen3.5-9B 装进 16GB 显存，接管 :8001
set -euo pipefail
MODEL_DIR="${1:-/models/Qwen3.5-9B}"
PORT="${2:-8001}"

nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 8192 \
  --gpu-memory-utilization "${3:-0.82}" \
  --quantization fp8_per_tensor \
  --trust-remote-code \
  --disable-log-requests \
  > /root/vllm-qwen.log 2>&1 &
echo $! > /root/vllm-qwen.pid
echo "qwen3.5-9b pid $(cat /root/vllm-qwen.pid) on :$PORT"
sleep 3
tail -n 10 /root/vllm-qwen.log
