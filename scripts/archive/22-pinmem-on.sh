#!/usr/bin/env bash
# 同一配置下开启 VLLM_WSL2_ENABLE_PIN_MEMORY=1，用于 A/B
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
CC='{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}'

echo "=== 开启前主机内存 ==="
free -g | head -2

pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
sleep 5

VLLM_WSL2_ENABLE_PIN_MEMORY=1 nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 --quantization fp8_per_tensor \
  --trust-remote-code --disable-log-requests -cc "$CC" > "$LOG" 2>&1 &
echo $! > /root/vllm-qwen.pid
echo "started pid $(cat /root/vllm-qwen.pid) with PIN_MEMORY=1"

for i in $(seq 1 30); do
  sleep 4
  if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
    echo "OK after $((i*4))s"
    break
  fi
  if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then
    echo "FAILED:"; grep -aE "ValueError|RuntimeError|CUDA error" "$LOG" | head -3
    exit 1
  fi
done

echo "=== 启动日志里 pinned memory 相关 ==="
grep -aE "Pinned host memory|pin_memory|UVA" "$LOG" | head -5 || echo "(无相关告警)"
echo "=== 开启后主机内存 ==="
free -g | head -2
