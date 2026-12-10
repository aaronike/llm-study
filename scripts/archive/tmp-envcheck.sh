#!/usr/bin/env bash
set -u
echo "=== full env of eval_server (2183) ==="
tr '\0' '\n' < /proc/2183/environ | sort > /tmp/env-2183.txt
cat /tmp/env-2183.txt
echo "=== my shell env HF ==="
env | grep -i -E 'HF|HUGGING' || echo "(none)"
echo "=== my shell cwd/home ==="
pwd; echo HOME=$HOME
echo "=== cache listing ==="
ls /root/.cache/huggingface/datasets/TIGER-Lab___mmlu-pro/ 2>/dev/null | head
du -sh /root/.cache/huggingface/datasets/TIGER-Lab___mmlu-pro 2>/dev/null
ls /models/datasets 2>/dev/null | head
