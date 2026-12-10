#!/usr/bin/env bash
set -uo pipefail
ROOT=/mnt/c/Users/admin/Documents/llm-study
LOGDIR="$ROOT/data/logs"
mkdir -p "$LOGDIR"
if [ -f "$LOGDIR/gateway.pid" ]; then
  pid=$(cat "$LOGDIR/gateway.pid")
  if kill -0 "$pid" 2>/dev/null; then kill "$pid" && echo "killed $pid"; fi
  rm -f "$LOGDIR/gateway.pid"
fi
pkill -f "$ROOT/server/gateway.py" 2>/dev/null
sleep 1
cd "$ROOT"
setsid nohup /opt/venv/bin/python -u "$ROOT/server/gateway.py" > "$LOGDIR/gateway.log" 2>&1 < /dev/null &
echo $! > "$LOGDIR/gateway.pid"
echo "started $(cat "$LOGDIR/gateway.pid")"
for i in $(seq 1 40); do
  sleep 0.5
  if curl -fsS -m 2 -o /dev/null http://127.0.0.1:8000/study; then echo "gateway up"; break; fi
done
sleep 0.5
echo "--- probes ---"
curl -s -m 3 -o /dev/null -w "study=%{http_code}\n" http://127.0.0.1:8000/study
curl -s -m 3 -o /dev/null -w "metrics=%{http_code}\n" http://127.0.0.1:8000/study/api/metrics
curl -s -m 3 -o /dev/null -w "data-metrics=%{http_code}\n" http://127.0.0.1:8000/data/metrics.json
curl -s -m 3 -o /dev/null -w "runtime=%{http_code}\n" http://127.0.0.1:8000/assets/runtime.js
curl -s -m 3 -o /dev/null -w "traversal=%{http_code}\n" "http://127.0.0.1:8000/data/../server/gateway.py"
curl -s -m 3 -o /dev/null -w "hidden=%{http_code}\n" "http://127.0.0.1:8000/data/nope.json"
tail -5 "$LOGDIR/gateway.log"
