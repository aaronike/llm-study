#!/usr/bin/env bash
# 启动控制台后端三件套：gateway(:8000) / chat(:8080) / eval(:8010)
# 模型推理实例（vLLM）请用 scripts/start-model.sh 单独管理。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/opt/venv/bin/python}"
LOGDIR="$ROOT/data/logs"
mkdir -p "$LOGDIR"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

start() {
  local name="$1" port="$2" probe="$3"; shift 3
  if curl -fsS -m 2 -o /dev/null "http://127.0.0.1:${port}${probe}" 2>/dev/null; then
    echo "[$name] already up on :$port"
    return 0
  fi
  setsid nohup "$@" > "$LOGDIR/$name.log" 2>&1 < /dev/null &
  echo $! > "$LOGDIR/$name.pid"
  echo "[$name] starting pid $! (log: data/logs/$name.log)"
}

start gateway 8000 /health "$PY" -u "$ROOT/server/gateway.py"
start chat    8080 /       "$PY" -u "$ROOT/server/chat_ui.py"
start eval    8010 /api/health "$PY" -u "$ROOT/server/eval_server.py"

echo
for i in $(seq 1 20); do
  sleep 2
  ok=0
  curl -fsS -m 2 -o /dev/null http://127.0.0.1:8000/study && ok=$((ok+1))
  curl -fsS -m 2 -o /dev/null http://127.0.0.1:8080/ && ok=$((ok+1))
  curl -fsS -m 2 -o /dev/null http://127.0.0.1:8010/api/health && ok=$((ok+1))
  echo "health: $ok/3"
  [ "$ok" -eq 3 ] && break
done
