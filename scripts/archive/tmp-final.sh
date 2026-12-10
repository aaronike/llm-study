#!/usr/bin/env bash
set -u
for e in 1796875677 1796875822; do echo "$e -> $(date -d @$e '+%F %T %Z')"; done
echo "=== final state ==="
ss -ltn | grep -E ':(8001|8002|8003) ' || true
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
pgrep -af 'vllm serve' | cut -c1-90
echo "=== 9B check ==="
pgrep -af 'Qwen3.5-9B' || echo "9B not running"
echo "=== gateway/eval/ui procs (untouched) ==="
ps -p 2135,2171,2183 -o pid,etime,cmd --no-headers | cut -c1-100
