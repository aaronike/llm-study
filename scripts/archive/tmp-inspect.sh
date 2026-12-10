#!/usr/bin/env bash
set -u
echo "=== eval_server env (HF*) ==="
tr '\0' '\n' < /proc/2183/environ | grep -i -E 'HF_|HUGGING|TRANSFORMERS' || echo "(none)"
echo "=== eval_runs ==="
ls -lt /mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/eval_runs 2>/dev/null | head -12
echo "=== HF cache dirs ==="
du -sh ~/.cache/huggingface 2>/dev/null; du -sh /models/datasets 2>/dev/null
ls ~/.cache/huggingface/datasets 2>/dev/null | head
echo "=== port 8002 ==="
ss -ltn | grep ':8002 ' || echo 'not yet'
nvidia-smi --query-gpu=memory.used --format=csv,noheader
