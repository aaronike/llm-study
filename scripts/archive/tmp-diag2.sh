#!/usr/bin/env bash
set -u
echo "=== child procs ==="
ps -eo pid,ppid,etime,%cpu,cmd | grep -E 'ninja|cc1|nvcc|gcc|clang|triton|ptxas' | grep -v grep | head
echo "=== top engine threads ==="
ps -T -p 8675 -o spid,etime,time,pcpu,stat,comm --sort=-pcpu 2>/dev/null | head -8
echo "=== py-spy? ==="
ls /opt/venv/bin/py-spy 2>/dev/null || echo no-py-spy
which py-spy 2>/dev/null || true
echo "=== perf? ==="
which perf 2>/dev/null || echo no-perf
echo "=== log tail 3 ==="
tail -n 3 /models/.run/vllm-qwen08.log
