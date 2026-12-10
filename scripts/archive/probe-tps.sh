#!/usr/bin/env bash
set -uo pipefail
echo "=== 当前实例参数（从 cmdline 读）==="
tr '\0' ' ' < "/proc/$(pgrep -f 'vllm serve' | head -1)/cmdline" 2>/dev/null; echo
echo
echo "=== spec / cudagraph 相关 flag ==="
/opt/venv/bin/vllm serve --help 2>&1 | grep -iE 'spec-method|speculative|spec-tokens|cudagraph|compile|enforce-eager' | head -25
echo
echo "=== qwen3_5 的 MTP 支持 ==="
grep -rn "MTP\|mtp" /opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5*.py 2>/dev/null | head -10
ls /opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/ | grep -i qwen3_5
