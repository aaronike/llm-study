#!/usr/bin/env bash
set -u
. /etc/os-release
echo "OS: $PRETTY_NAME"
echo "Kernel: $(uname -r)"
echo "python3: $(python3 -V 2>&1)"
echo "pip3: $(command -v pip3 || echo missing)"
python3 -c 'import venv; print("venv: ok")' 2>&1 | tail -1
echo "--- resources ---"
free -g | head -2
df -h / | tail -1
echo "cpus: $(nproc)"
echo "--- network ---"
curl -sS -o /dev/null -w "tuna-pypi: %{http_code} %{time_total}s\n" --max-time 10 https://pypi.tuna.tsinghua.edu.cn/simple/
curl -sS -o /dev/null -w "hf-mirror: %{http_code} %{time_total}s\n" --max-time 10 https://hf-mirror.com
curl -sS -o /dev/null -w "pytorch-cu128: %{http_code} %{time_total}s\n" --max-time 10 https://download.pytorch.org/whl/cu128/
echo "--- apt sources ---"
head -25 /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || head -10 /etc/apt/sources.list
