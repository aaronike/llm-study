#!/usr/bin/env bash
set -u
P=8675
echo "log bytes: $(wc -c < /models/.run/vllm-qwen08.log)"
u1=$(awk '{print $14+$15}' /proc/$P/stat 2>/dev/null || echo 0)
sleep 3
u2=$(awk '{print $14+$15}' /proc/$P/stat 2>/dev/null || echo 0)
echo "engine cpu ticks in 3s: $((u2 - u1))"
echo "state: $(awk '{print $3}' /proc/$P/stat 2>/dev/null)"
echo "wchan: $(cat /proc/$P/wchan 2>/dev/null)"
echo "threads: $(ls /proc/$P/task 2>/dev/null | wc -l)"
echo "--- nvidia-smi ---"
nvidia-smi --query-gpu=memory.used,utilization.gpu,utilization.memory --format=csv,noheader
echo "--- last 15 log lines ---"
tail -n 15 /models/.run/vllm-qwen08.log
echo "--- 8002 ---"
ss -ltn | grep ':8002 ' || echo down
