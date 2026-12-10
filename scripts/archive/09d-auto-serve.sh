#!/usr/bin/env bash
# 自动尝试多组配置，直到 vLLM 健康检查通过
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
PIDF=/root/vllm-qwen.pid

try() {
  local ctx="$1" mbt="$2" util="$3" seqs="$4"
  echo "=== try ctx=$ctx mbt=$mbt util=$util seqs=$seqs $(date +%T)"
  if [ -f "$PIDF" ]; then kill "$(cat "$PIDF")" 2>/dev/null || true; sleep 3; fi
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  sleep 2
  nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
    --served-model-name qwen3.5-9b \
    --host 0.0.0.0 --port "$PORT" \
    --max-model-len "$ctx" \
    --max-num-batched-tokens "$mbt" \
    --max-num-seqs "$seqs" \
    --gpu-memory-utilization "$util" \
    --quantization fp8_per_tensor \
    --trust-remote-code --enforce-eager --disable-log-requests \
    > "$LOG" 2>&1 &
  echo $! > "$PIDF"

  for i in $(seq 1 30); do
    sleep 4
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo "OK ctx=$ctx mbt=$mbt util=$util seqs=$seqs after $((i*4))s"
      grep -E "Available KV cache|GPU KV cache|maximum model length" "$LOG" | tail -3
      return 0
    fi
    if grep -q "Engine core initialization failed\|No available memory\|ValueError: To serve" "$LOG" 2>/dev/null; then
      echo "FAIL ctx=$ctx mbt=$mbt util=$util seqs=$seqs"
      grep -E "ValueError: To serve|No available memory" "$LOG" | head -1
      return 1
    fi
  done
  echo "TIMEOUT ctx=$ctx"
  return 1
}

# 依次尝试：长上下文优先，逐步降低压力
try 8192 1024 0.91 4 && exit 0
try 8192 512 0.91 2 && exit 0
try 4096 1024 0.91 8 && exit 0
try 4096 512 0.90 4 && exit 0
try 2304 512 0.90 4 && exit 0
try 2048 512 0.90 4 && exit 0
echo "ALL CONFIGS FAILED"
exit 1
