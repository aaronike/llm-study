#!/usr/bin/env bash
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
CC='{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}'
BENCH=/mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/bench_cmp.py

wait_down() {
  for _ in $(seq 1 30); do
    curl -sS -m 1 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null || return 0
    sleep 1
  done
  return 1
}

run_cfg() {
  local pin="$1"
  local common=(
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT"
    --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4
    --gpu-memory-utilization 0.90 --quantization fp8_per_tensor
    --trust-remote-code --disable-log-requests -cc "$CC"
  )
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  wait_down || { echo "port still busy"; return 1; }
  sleep 3

  if [ "$pin" = "1" ]; then
    VLLM_WSL2_ENABLE_PIN_MEMORY=1 nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" > "$LOG" 2>&1 &
  else
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" > "$LOG" 2>&1 &
  fi
  echo $! > /root/vllm-qwen.pid

  local ok=0
  for i in $(seq 1 60); do
    sleep 3
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then ok=1; echo "PIN=$pin ready after $((i*3))s"; break; fi
    if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then echo "PIN=$pin FAILED"; grep -aE "ValueError" "$LOG" | head -1; return 1; fi
  done
  [ "$ok" = "1" ] || { echo "PIN=$pin TIMEOUT"; return 1; }

  grep -aE "CUDAGraph memory|GPU KV cache size|Pinned host memory" "$LOG" | tail -3
  echo "--- PIN=$pin bench ---"
  /opt/venv/bin/python "$BENCH" 8001 qwen3.5-9b "pin${pin}" 2>&1 | tail -5
  echo
}

run_cfg 0
run_cfg 1
