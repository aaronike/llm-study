#!/usr/bin/env bash
set -uo pipefail
echo "=== 安装 math 依赖 ==="
/opt/venv/bin/pip install -q math_verify antlr4-python3-runtime==4.11 -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | tail -3
/opt/venv/bin/python - <<'PY'
mods = ["sympy", "math_verify", "antlr4"]
for m in mods:
    try:
        __import__(m)
        print(m, "ok")
    except Exception as e:
        print(m, "MISSING", e)
PY

echo
echo "=== hellaswag run 日志尾部 ==="
LOG=$(ls -t /mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/eval_runs/*.log | head -1)
echo "$LOG"
tail -15 "$LOG"
