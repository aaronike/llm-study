#!/usr/bin/env bash
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log

start() {
  local ctx="$1" seqs="$2" mbt="$3" util="$4" cc="$5"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  sleep 5
  nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
    --max-model-len "$ctx" --max-num-batched-tokens "$mbt" --max-num-seqs "$seqs" \
    --gpu-memory-utilization "$util" --quantization fp8_per_tensor \
    --trust-remote-code --disable-log-requests -cc "$cc" > "$LOG" 2>&1 &
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 30); do
    sleep 4
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo "OK ctx=$ctx seqs=$seqs util=$util cc=$cc after $((i*4))s"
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

start 2048 8 1024 0.92 '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1,2,4]}' && exit 0
start 2048 8 1024 0.90 '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1,2]}' && exit 0
start 2048 4 512 0.90 '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}' && exit 0
echo FAILED
