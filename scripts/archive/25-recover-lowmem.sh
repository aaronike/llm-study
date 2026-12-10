#!/usr/bin/env bash
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log

start() {
  local ctx="$1" mbt="$2" seqs="$3" mode="$4" cc="${5:-}"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  for _ in $(seq 1 20); do curl -sS -m 1 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null || break; sleep 1; done
  sleep 3
  local common=(
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT"
    --max-model-len "$ctx" --max-num-batched-tokens "$mbt" --max-num-seqs "$seqs"
    --gpu-memory-utilization 0.90 --quantization fp8_per_tensor
    --trust-remote-code --disable-log-requests
  )
  if [ "$mode" = "graph" ]; then
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" -cc "$cc" > "$LOG" 2>&1 &
  else
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" --enforce-eager > "$LOG" 2>&1 &
  fi
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 40); do
    sleep 3
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then
      echo "OK ctx=$ctx mbt=$mbt seqs=$seqs mode=$mode after $((i*3))s"
      grep -aE "GPU KV cache size" "$LOG" | tail -1
      return 0
    fi
    if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then
      echo "FAIL ctx=$ctx mbt=$mbt seqs=$seqs mode=$mode: $(grep -aE 'ValueError' "$LOG" | head -1 | cut -c1-90)"
      return 1
    fi
  done
  echo TIMEOUT ctx=$ctx; return 1
}

start 2048 256 2 graph '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}' && exit 0
start 2048 256 2 eager && exit 0
start 1536 256 1 eager && exit 0
start 1024 256 1 eager && exit 0
echo ALLFAILED
