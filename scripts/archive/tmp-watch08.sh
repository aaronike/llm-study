#!/usr/bin/env bash
set -u
p=$(cat /models/.run/vllm-qwen08.pid 2>/dev/null || echo none)
echo "pid=$p alive=$(kill -0 "$p" 2>/dev/null && echo yes || echo no)"
echo "log bytes: $(wc -c < /models/.run/vllm-qwen08.log 2>/dev/null)"
tail -n 40 /models/.run/vllm-qwen08.log 2>/dev/null
echo "=== ports ==="
ss -ltn | grep -E ':800[0-9] ' || true
echo "=== gpu procs ==="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
