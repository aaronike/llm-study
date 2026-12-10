#!/usr/bin/env bash
set -uo pipefail
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME=/models/.hf
mkdir -p /models/Qwen3.5-9B

echo "start $(date -Is)" > /root/qwen-dl.log
setsid /opt/venv/bin/hf download Qwen/Qwen3.5-9B \
  --local-dir /models/Qwen3.5-9B \
  --max-workers 4 >> /root/qwen-dl.log 2>&1 &
echo $! > /root/qwen-dl.pid
echo "pid $(cat /root/qwen-dl.pid)"
