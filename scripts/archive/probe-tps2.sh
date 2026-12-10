#!/usr/bin/env bash
set -uo pipefail
echo "=== spec 相关参数（arg_utils.py）==="
grep -rn "speculative_config\|spec-method\|spec_method\|num_speculative_tokens" \
  /opt/venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py 2>/dev/null | head -15
echo
echo "=== compilation-config 参数 ==="
grep -rn "cudagraph_mode\|cudagraph_capture_sizes\|compilation_config" \
  /opt/venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py 2>/dev/null | head -12
echo
echo "=== CLI 帮助里的这两个 flag ==="
/opt/venv/bin/vllm serve --help 2>&1 | grep -iE -- '--speculative-config|--compilation-config|--max-num-seqs|--async-scheduling' | head -10
