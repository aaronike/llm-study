#!/usr/bin/env bash
set -u
echo "=== qwen08 log tail (with ts) ==="
tail -n 12 /models/.run/vllm-qwen08.log | cut -c1-160
echo "=== nemotron log tail (with ts) ==="
tail -n 12 /models/.run/vllm-nemotron.log | cut -c1-160
echo "=== sizes ==="
du -sh /models/Qwen3.5-0.8B /models/Nemotron-3.5-Bolt-E2B-BF16
du -sh /models/Nemotron-3.5-Bolt-E2B-BF16/.cache 2>/dev/null
df -h /models | tail -1
echo "=== file counts ==="
find /models/Qwen3.5-0.8B -maxdepth 1 -type f | wc -l
find /models/Nemotron-3.5-Bolt-E2B-BF16 -maxdepth 1 -type f | wc -l
ls -la /models/Nemotron-3.5-Bolt-E2B-BF16/model-00001-of-00001.safetensors /models/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors
echo "=== downloads logs summary ==="
grep -a -o 'Downloaded' /models/.dl/qwen08.log | head -1
grep -a 'Fetching 13 files' -c /models/.dl/qwen08.log || true
stat -c '%n %s bytes' /models/.dl/qwen08.log /models/.dl/nemotron.log
