#!/usr/bin/env bash
# Qwen3.5-0.8B -> :8002
set -u
mkdir -p /models/.run
if ss -ltn | grep -q ':8002 '; then echo "8002 already in use"; exit 1; fi
nohup /opt/venv/bin/python3 /opt/venv/bin/vllm serve /models/Qwen3.5-0.8B \
  --served-model-name qwen3.5-0.8b --host 0.0.0.0 --port 8002 \
  --max-model-len 4096 --max-num-seqs 4 \
  --gpu-memory-utilization 0.18 --kv-cache-memory=600000000 \
  --trust-remote-code --disable-log-requests \
  > /models/.run/vllm-qwen08.log 2>&1 &
echo $! > /models/.run/vllm-qwen08.pid
date +%s > /models/.run/vllm-qwen08.start
echo "started pid $(cat /models/.run/vllm-qwen08.pid) at $(cat /models/.run/vllm-qwen08.start)"
