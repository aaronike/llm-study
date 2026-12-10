#!/usr/bin/env bash
set -u
echo "=== pids ==="
for f in qwen08 nemotron; do
  p=$(cat /models/.dl/$f.pid 2>/dev/null || echo none)
  if [ "$p" != "none" ] && kill -0 "$p" 2>/dev/null; then
    echo "$f pid=$p RUNNING $(ps -p "$p" -o etime= 2>/dev/null)"
  else
    echo "$f pid=$p NOT-RUNNING"
  fi
done
echo "=== sizes ==="
du -sh /models/Qwen3.5-0.8B /models/Nemotron-3.5-Bolt-E2B-BF16 2>/dev/null
echo "=== incomplete files ==="
find /models/Qwen3.5-0.8B /models/Nemotron-3.5-Bolt-E2B-BF16 -name '*.incomplete' -printf '%p %s\n' 2>/dev/null | head
echo "=== logs tail ==="
tail -c 500 /models/.dl/qwen08.log; echo
tail -c 500 /models/.dl/nemotron.log; echo
echo "=== gpu ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "=== ports ==="
ss -ltn | grep -E ':(8000|8001|8002|8003|8010|8080) ' || true
