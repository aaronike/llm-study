#!/usr/bin/env bash
set -uo pipefail
DOCS=/mnt/c/Users/admin/Documents/llm-study/docs
pkill -f "http.server 8099" 2>/dev/null
sleep 0.5
cd "$DOCS"
setsid nohup python3 -m http.server 8099 --bind 0.0.0.0 > /tmp/static8099.log 2>&1 < /dev/null &
echo $! > /tmp/static8099.pid
sleep 1
for i in $(seq 1 20); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 2 http://127.0.0.1:8099/study.html || true)
  if [ "$code" = "200" ]; then echo "static up (study.html 200)"; break; fi
  sleep 0.5
done
curl -s -o /dev/null -w "index=%{http_code} runtime=%{http_code}\n" http://127.0.0.1:8099/index.html
curl -s -o /dev/null -w "data-metrics=%{http_code}\n" http://127.0.0.1:8099/data/metrics.json
