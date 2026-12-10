#!/usr/bin/env bash
# 干净 A/B：同一配置，先 PIN=0 再 PIN=1，各测一次
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
CC='{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}'
BENCH=/mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/bench_cmp.py

run_cfg() {
  local pin="$1"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  sleep 6
  if [ "$pin" = "1" ]; then
    VLLM_WSL2_ENABLE_PIN_MEMORY=1 nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
      --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
      --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4 \
      --gpu-memory-utilization 0.90 --quantization fp8_per_tensor \
      --trust-remote-code --disable-log-requests -cc "$CC" > "$LOG" 2>&1 &
  else
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
      --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
      --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4 \
      --gpu-memory-utilization 0.90 --quantization fp8_per_tensor \
      --trust-remote-code --disable-log-requests -cc "$CC" > "$LOG" 2>&1 &
  fi
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 30); do
    sleep 4
    curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
  done
  echo "--- PIN=$pin 启动完成，关键日志 ---"
  grep -aE "CUDAGraph memory|GPU KV cache size|Pinned host memory" "$LOG" | tail -3
  echo "--- PIN=$pin 性能 ---"
  /opt/venv/bin/python "$BENCH" 8001 qwen3.5-9b "pin${pin}" 2>&1 | tail -5
  echo
}

run_cfg 0
run_cfg 1
