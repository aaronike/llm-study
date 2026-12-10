#!/usr/bin/env bash
set -uo pipefail

echo "=== envs.py 里的定义 ==="
grep -rn -A6 "VLLM_WSL2_ENABLE_PIN_MEMORY" /opt/venv/lib/python3.12/site-packages/vllm/envs.py | head -30

echo
echo "=== is_pin_memory_available 实现 ==="
grep -rn -B4 -A25 "def is_pin_memory_available" /opt/venv/lib/python3.12/site-packages/vllm/platforms/cuda.py | head -60

echo
echo "=== 谁在用 pin_memory / UVA buffer ==="
grep -rn "is_pin_memory_available" /opt/venv/lib/python3.12/site-packages/vllm/ --include=*.py | head -15

echo
echo "=== 本机内核 / WSL 版本 ==="
uname -r
cat /proc/version

echo
echo "=== 当前运行实例环境 ==="
PID=$(pgrep -f "vllm serve" | head -1)
tr '\0' '\n' < "/proc/$PID/environ" 2>/dev/null | grep -iE "PIN_MEMORY|WSL" || echo "(未设置 PIN_MEMORY 相关变量)"
