#!/usr/bin/env bash
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log

start() {
  local ctx="$1" util="$2" seqs="$3" extra="$4"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  sleep 4
  # shellcheck disable=SC2086
  nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
    --max-model-len "$ctx" --max-num-batched-tokens 512 --max-num-seqs "$seqs" \
    --gpu-memory-utilization "$util" --quantization fp8_per_tensor \
    --trust-remote-code --disable-log-requests $extra \
    -cc '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1,2,4,8]}' \
    > "$LOG" 2>&1 &
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 30); do
    sleep 4
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo "OK ctx=$ctx util=$util extra='$extra' after $((i*4))s"
      grep -aE "GPU KV cache size|speculative" "$LOG" | tail -2
      return 0
    fi
    if grep -aq "Engine core initialization failed\|Traceback" "$LOG" 2>/dev/null; then
      echo "FAIL ctx=$ctx: $(grep -aE 'ValueError|RuntimeError|NotImplementedError|No available' "$LOG" | head -1 | cut -c1-150)"
      return 1
    fi
  done
  echo TIMEOUT; return 1
}

start 1728 0.92 4 "--spec-method mtp --spec-tokens 2" && exit 0
start 1536 0.92 4 "--spec-method mtp --spec-tokens 2" && exit 0
start 1728 0.92 4 "" && exit 0
echo ALLFAILED
