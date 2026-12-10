#!/usr/bin/env bash
set -u
echo "=== ready lines 8002 ==="
grep -n -E 'Application startup complete|Started server process' /models/.run/vllm-qwen08.log | head -3
echo "=== ready lines 8003 ==="
grep -n -E 'Application startup complete|Started server process' /models/.run/vllm-nemotron.log | head -3
echo "=== 8003 startup important lines ==="
grep -n -E 'Loading model|Model loading took|KV cache|graph|Compil|warmup|encoder' /models/.run/vllm-nemotron.log | head -12
echo "=== 8002 important lines ==="
grep -n -E 'Model loading took|KV cache|graph|Compil|warmup' /models/.run/vllm-qwen08.log | head -10
echo "=== gpu now ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
nvidia-smi | tail -12
echo "=== start epochs ==="
for f in vllm-qwen08 vllm-nemotron; do echo "$f start=$(cat /models/.run/$f.start)"; done
echo "=== log mtimes (ready approx) ==="
stat -c '%n %y' /models/.run/vllm-qwen08.log /models/.run/vllm-nemotron.log
