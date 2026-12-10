#!/usr/bin/env bash
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
PIDF=/root/vllm-qwen.pid

try() {
  local ctx="$1" mbt="$2" util="$3" seqs="$4"
  echo "=== try ctx=$ctx mbt=$mbt util=$util seqs=$seqs $(date +%T)"
  [ -f "$PIDF" ] && kill "$(cat "$PIDF")" 2>/dev/null || true
  sleep 4
  nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
    --max-model-len "$ctx" --max-num-batched-tokens "$mbt" --max-num-seqs "$seqs" \
    --gpu-memory-utilization "$util" --quantization fp8_per_tensor \
    --trust-remote-code --enforce-eager --disable-log-requests \
    > "$LOG" 2>&1 &
  echo $! > "$PIDF"
  for i in $(seq 1 24); do
    sleep 4
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo "OK ctx=$ctx after $((i*4))s"
      grep -aE "Available KV cache|GPU KV cache size" "$LOG" | tail -2
      return 0
    fi
    if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then
      echo "FAIL ctx=$ctx"
      grep -aE "ValueError: To serve|No available memory" "$LOG" | head -1
      return 1
    fi
  done
  echo "TIMEOUT ctx=$ctx"; return 1
}

try 4096 512 0.90 4 && exit 0
try 3072 512 0.90 4 && exit 0
try 2304 512 0.90 4 && exit 0
echo "ALL FAILED"
