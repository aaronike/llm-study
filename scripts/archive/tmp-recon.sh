#!/usr/bin/env bash
set -u
echo "=== 9B launch cmdline ==="
tr '\0' ' ' < /proc/5207/cmdline; echo
echo "=== eval_server cwd/cmd ==="
readlink /proc/2183/cwd; tr '\0' ' ' < /proc/2183/cmdline; echo
echo "=== disk /models ==="
df -h /models | tail -2
echo "=== /models contents ==="
ls -la /models
echo "=== hf cli ==="
/opt/venv/bin/hf --version 2>&1 | head -2
echo "=== vllm version ==="
/opt/venv/bin/vllm --version 2>&1 | tail -1
echo "=== gpu procs ==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
echo "=== free mem ==="
free -g
echo "=== env ==="
env | grep -i -E 'HF_|VLLM' | sort
