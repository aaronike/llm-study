#!/usr/bin/env bash
# 实验配置：开启 torch.compile + CUDA Graphs（小捕获尺寸以省显存）
set -euo pipefail
MODEL_DIR=/models/Qwen3.5-9B
PORT=8001
LOG=/root/vllm-qwen.log

pkill -f "vllm serve $MODEL_DIR" 2>/dev/null || true
sleep 4

nohup /opt/venv/bin/vllm serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b --host 0.0.0.0 --port "$PORT" \
  --max-model-len 2304 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 --quantization fp8_per_tensor \
  --trust-remote-code --disable-log-requests \
  -cc '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}' \
  > "$LOG" 2>&1 &
echo $! > /root/vllm-qwen.pid
echo "started pid $(cat /root/vllm-qwen.pid)"
for i in $(seq 1 30); do
  sleep 4
  if curl -sS -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
    echo "OK after $((i*4))s"
    grep -aE "GPU KV cache size|Available KV cache" "$LOG" | tail -2
    exit 0
  fi
  if grep -aq "Engine core initialization failed\|No available memory" "$LOG" 2>/dev/null; then
    echo "FAIL:"; grep -aE "ValueError: To serve|No available memory|OutOfMemory" "$LOG" | head -2
    exit 1
  fi
  if ! kill -0 "$(cat /root/vllm-qwen.pid)" 2>/dev/null; then echo "PROC DIED"; tail -20 "$LOG"; exit 1; fi
done
echo TIMEOUT; exit 1
