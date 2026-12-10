#!/usr/bin/env bash
# Nemotron-3.5-Bolt-E2B-BF16 -> :8003 (BF16, Gemma4ForConditionalGeneration)
set -u
mkdir -p /models/.run
if ss -ltn | grep -q ':8003 '; then echo "8003 already in use"; exit 1; fi
nohup /opt/venv/bin/python3 /opt/venv/bin/vllm serve /models/Nemotron-3.5-Bolt-E2B-BF16 \
  --served-model-name nemotron-3.5-bolt-e2b --host 0.0.0.0 --port 8003 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.62 --kv-cache-memory=1000000000 \
  --trust-remote-code --disable-log-requests \
  > /models/.run/vllm-nemotron.log 2>&1 &
echo $! > /models/.run/vllm-nemotron.pid
date +%s > /models/.run/vllm-nemotron.start
echo "started pid $(cat /models/.run/vllm-nemotron.pid) at $(cat /models/.run/vllm-nemotron.start)"
