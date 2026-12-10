#!/usr/bin/env bash
# 最终配置：ctx 2048 + 仅捕获 batch=1 的 CUDA Graph（最稳且单流最快）
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
CC='{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}'

start() {
  local ctx="$1" seqs="$2" mbt="$3" util="$4"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  sleep 5
  nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
    --max-model-len "$ctx" --max-num-batched-tokens "$mbt" --max-num-seqs "$seqs" \
    --gpu-memory-utilization "$util" --quantization fp8_per_tensor \
    --trust-remote-code --disable-log-requests -cc "$CC" > "$LOG" 2>&1 &
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 30); do
    sleep 4
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo "OK ctx=$ctx seqs=$seqs mbt=$mbt util=$util after $((i*4))s"
      grep -aE "GPU KV cache size" "$LOG" | tail -1
      return 0
    fi
    if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then
      echo "FAIL: $(grep -aE 'ValueError' "$LOG" | head -1 | cut -c1-110)"
      return 1
    fi
  done
  echo TIMEOUT; return 1
}

for attempt in 1 2 3; do
  [ "$attempt" -gt 1 ] && sleep 8
  start 2048 4 512 0.90 && exit 0
done
start 2048 4 512 0.88 && exit 0
echo "降级：eager 2304"
pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
sleep 5
nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
  --max-model-len 2304 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 --quantization fp8_per_tensor \
  --trust-remote-code --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
echo $! > /root/vllm-qwen.pid
for i in $(seq 1 30); do sleep 4; curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && { echo "eager fallback OK"; exit 0; }; done
echo ALLFAILED
