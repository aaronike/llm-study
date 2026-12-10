#!/usr/bin/env bash
set -euo pipefail

if [ -f /root/gw.pid ] && kill -0 "$(cat /root/gw.pid)" 2>/dev/null; then
  echo "already running pid $(cat /root/gw.pid)"
  exit 0
fi

setsid /opt/venv/bin/python -u \
  /mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/gateway.py \
  > /root/gateway.log 2>&1 < /dev/null &
echo $! > /root/gw.pid

sleep 2
echo "started pid $(cat /root/gw.pid)"
cat /root/gateway.log
