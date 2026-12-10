#!/usr/bin/env bash
set -uo pipefail

echo "=== quantization registry (__init__.py) ==="
grep -nE '^\s*"[a-z0-9_]+": ' /opt/venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/__init__.py | head -40

echo
echo "=== vllm serve --help : quantization 相关 ==="
/opt/venv/bin/vllm serve --help 2>&1 | grep -n -i -B1 -A6 -- '--quantization' | head -40

echo
echo "=== vllm serve --help : kv cache dtype 相关 ==="
/opt/venv/bin/vllm serve --help 2>&1 | grep -n -i -A6 -- '--kv-cache-dtype' | head -30
