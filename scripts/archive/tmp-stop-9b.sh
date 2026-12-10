#!/usr/bin/env bash
set -u
PID=$(cat /root/vllm-qwen.pid 2>/dev/null || echo "")
echo "9B pid=$PID"
if [ -n "$PID" ]; then kill "$PID" 2>/dev/null || true; fi
for i in $(seq 1 90); do
  if ! kill -0 "$PID" 2>/dev/null; then echo "9B exited after ${i}s"; break; fi
  sleep 1
done
pkill -f 'vllm serve /models/Qwen3.5-9B' 2>/dev/null || true
sleep 3
echo "=== vllm procs ==="
pgrep -af 'vllm serve' || echo "no vllm serve"
echo "=== gpu ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "=== port 8001 ==="
ss -ltn | grep ':8001 ' || echo "8001 free"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true
