#!/usr/bin/env bash
# Qwen3.5-9B 重试：更低上下文 + 更高显存预算 + enforce-eager，优先保证能跑起来
set -euo pipefail
MODEL_DIR="${1:-/models/Qwen3.5-9B}"
PORT="${2:-8001}"

nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 4096 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.90 \
  --quantization fp8_per_tensor \
  --trust-remote-code \
  --enforce-eager \
  --disable-log-requests \
  > /root/vllm-qwen.log 2>&1 &
echo $! > /root/vllm-qwen.pid
echo "qwen3.5-9b pid $(cat /root/vllm-qwen.pid) on :$PORT (fp8, ctx 4096, eager)"
sleep 3
