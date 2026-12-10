#!/usr/bin/env bash
# 停止控制台后端三件套（不动 vLLM 模型实例）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGDIR="$ROOT/data/logs"
for name in gateway chat eval; do
  pidfile="$LOGDIR/$name.pid"
  if [ -f "$pidfile" ]; then
    pid=$(cat "$pidfile")
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null && echo "[$name] stopped pid $pid"
    fi
    rm -f "$pidfile"
  fi
done
# 兜底
pkill -f "$ROOT/server/gateway.py" 2>/dev/null
pkill -f "$ROOT/server/chat_ui.py" 2>/dev/null
pkill -f "$ROOT/server/eval_server.py" 2>/dev/null
echo done
