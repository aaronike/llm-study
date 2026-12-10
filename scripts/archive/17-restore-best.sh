#!/usr/bin/env bash
# 恢复「最优可用」配置：ctx 1728 + CUDA Graphs（无 torch.compile）
# 桌面显存波动时自动重试，再不行逐级降级
set -uo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log
CC='{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1,2,4,8]}'

start() {
  local ctx="$1" seqs="$2" util="$3" eager="${4:-0}"
  pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
  sleep 5
  local common=(
    --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT"
    --max-model-len "$ctx" --max-num-batched-tokens 1024 --max-num-seqs "$seqs"
    --gpu-memory-utilization "$util" --quantization fp8_per_tensor
    --trust-remote-code --disable-log-requests
  )
  if [ "$eager" = "1" ]; then
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" --enforce-eager > "$LOG" 2>&1 &
  else
    nohup /opt/venv/bin/vllm serve "$MODEL_DIR" "${common[@]}" -cc "$CC" > "$LOG" 2>&1 &
  fi
  echo $! > /root/vllm-qwen.pid
  for i in $(seq 1 30); do
    sleep 4
    if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
      echo "OK ctx=$ctx seqs=$seqs util=$util eager=$eager after $((i*4))s"
      grep -aE "GPU KV cache size" "$LOG" | tail -1
      return 0
    fi
    if grep -aq "Engine core initialization failed" "$LOG" 2>/dev/null; then
      echo "FAIL ctx=$ctx eager=$eager: $(grep -aE 'ValueError' "$LOG" | head -1 | cut -c1-110)"
      return 1
    fi
  done
  echo TIMEOUT ctx=$ctx eager=$eager; return 1
}

for attempt in 1 2 3; do
  [ "$attempt" -gt 1 ] && sleep 10
  start 1728 8 0.92 0 && exit 0
done
start 1536 8 0.92 0 && exit 0
echo "降级到 eager / ctx 2304"
start 2304 4 0.90 1 && exit 0
echo ALLFAILED
