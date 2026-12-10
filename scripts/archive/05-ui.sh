#!/usr/bin/env bash
set -euo pipefail

if [ -f /root/ui.pid ] && kill -0 "$(cat /root/ui.pid)" 2>/dev/null; then
  echo "already running pid $(cat /root/ui.pid)"
  exit 0
fi

setsid /opt/venv/bin/python -u \
  /mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/chat_ui.py \
  > /root/ui.log 2>&1 < /dev/null &
echo $! > /root/ui.pid

sleep 2
echo "started pid $(cat /root/ui.pid)"
cat /root/ui.log
