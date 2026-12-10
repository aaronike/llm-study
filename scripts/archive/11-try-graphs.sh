#!/usr/bin/env bash
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log

try() {
  local ctx="$1" util="$2" seqs="$3" mode="$4" cc="$5" mbt="${6:-512}"
  echo "=== try graphs: ctx=$ctx util=$util seqs=$seqs mode=$mode mbt=$mbt $(date +%T)"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  sleep 4
  nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
    --max-model-len "$ctx" --max-num-batched-tokens "$mbt" --max-num-seqs "$seqs" \
    --gpu-memory-utilization "$util" --quantization fp8_per_tensor \
    --trust-remote-code --disable-log-requests \
    -cc "$cc" > "$LOG" 2>&1 &
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 24); do
    sleep 4
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo "OK ctx=$ctx util=$util seqs=$seqs mode=$mode after $((i*4))s"
      grep -aE "GPU KV cache size" "$LOG" | tail -1
      return 0
    fi
    if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then
      echo "FAIL: $(grep -aE 'ValueError: To serve|No available memory' "$LOG" | head -1 | cut -c1-150)"
      return 1
    fi
  done
  echo "TIMEOUT"; return 1
}

# 1) graphs only (no torch.compile), util 0.92
try 2304 0.92 4 none '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1,2,4,8]}' && exit 0
# 2) graphs + compile, util 0.92
try 2304 0.92 4 full '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}' && exit 0
# 3) graphs only, ctx 2048
try 2048 0.92 4 none '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1,2,4,8]}' && exit 0
# 4) 回到可用基线（eager）
echo "=== fallback to eager"
pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
sleep 4
nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
  --max-model-len 2304 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 --quantization fp8_per_tensor \
  --trust-remote-code --enforce-eager --disable-log-requests > "$LOG" 2>&1 &
echo $! > /root/vllm-qwen.pid
for i in $(seq 1 24); do sleep 4; curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && { echo "fallback OK"; exit 0; }; done
echo "fallback FAILED"
