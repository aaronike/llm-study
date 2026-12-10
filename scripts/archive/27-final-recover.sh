#!/usr/bin/env bash
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
CC='{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}'

start() {
  local tag="$1" ctx="$2" mbt="$3" seqs="$4" kvm="$5" graph="$6"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  for _ in $(seq 1 20); do curl -sS -m 1 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null || break; sleep 1; done
  sleep 3
  local common=(
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT"
    --max-model-len "$ctx" --max-num-batched-tokens "$mbt" --max-num-seqs "$seqs"
    --gpu-memory-utilization 0.90 --quantization fp8_per_tensor
    --trust-remote-code --disable-log-requests --kv-cache-memory="$kvm"
  )
  if [ "$graph" = "1" ]; then
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" -cc "$CC" > "$LOG" 2>&1 &
  else
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" --enforce-eager > "$LOG" 2>&1 &
  fi
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 40); do
    sleep 3
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then
      echo "OK [$tag] after $((i*3))s"; grep -aE "GPU KV cache size|CUDAGraph memory" "$LOG" | tail -2; return 0
    fi
    if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then
      echo "FAIL [$tag]: $(grep -aE 'ValueError|RuntimeError' "$LOG" | head -1 | cut -c1-100)"; return 1
    fi
  done
  echo "TIMEOUT [$tag]"; return 1
}

start "kv1.2G+graph" 2048 256 2 1200000000 1 && exit 0
start "kv1.2G+eager" 2048 256 2 1200000000 0 && exit 0
echo ALLFAILED
