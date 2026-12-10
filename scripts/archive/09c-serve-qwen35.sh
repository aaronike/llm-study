#!/usr/bin/env bash
# Qwen3.5-9B 第三次尝试：CPU offload 2GB 腾显存，目标 ctx 8192
set -euo pipefail
MODEL_DIR="${1:-/models/Qwen3.5-9B}"
PORT="${2:-8001}"

export VLLM_WSL2_ENABLE_PIN_MEMORY=1

nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 8192 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.90 \
  --cpu-offload-gb 2 \
  --quantization fp8_per_tensor \
  --trust-remote-code \
  --enforce-eager \
  --disable-log-requests \
  > /root/vllm-qwen.log 2>&1 &
echo $! > /root/vllm-qwen.pid
echo "qwen3.5-9b pid $(cat /root/vllm-qwen.pid) on :$PORT (fp8, ctx 8192, cpu-offload 2G, eager)"
sleep 3
