#!/usr/bin/env bash
set -uo pipefail
echo "=== fp8_per_tensor / fp8_e5m2 是否在 registries 里 ==="
grep -rn "fp8_per_tensor" /opt/venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/__init__.py \
  /opt/venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/online/*.py 2>/dev/null | head -10
echo
echo "=== kv-cache-dtype 可选值 ==="
grep -rn "fp8_e5m2\|e5m2" /opt/venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/kv_cache.py 2>/dev/null | head -8
