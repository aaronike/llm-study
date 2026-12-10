#!/usr/bin/env bash
set -u
mkdir -p /models/.dl
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0

nohup /opt/venv/bin/hf download Qwen/Qwen3.5-0.8B --local-dir /models/Qwen3.5-0.8B --max-workers 4 \
  > /models/.dl/qwen08.log 2>&1 &
echo $! > /models/.dl/qwen08.pid

nohup /opt/venv/bin/hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 --local-dir /models/Nemotron-3.5-Bolt-E2B-BF16 --max-workers 4 \
  > /models/.dl/nemotron.log 2>&1 &
echo $! > /models/.dl/nemotron.pid

sleep 3
echo "qwen pid: $(cat /models/.dl/qwen08.pid)"
echo "nemotron pid: $(cat /models/.dl/nemotron.pid)"
echo "--- qwen log ---"; head -20 /models/.dl/qwen08.log
echo "--- nemotron log ---"; head -20 /models/.dl/nemotron.log
ps -p "$(cat /models/.dl/qwen08.pid)" -o pid,etime,cmd --no-headers 2>/dev/null
ps -p "$(cat /models/.dl/nemotron.pid)" -o pid,etime,cmd --no-headers 2>/dev/null
