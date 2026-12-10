#!/usr/bin/env bash
set -u
echo "=== listening ==="
ss -ltnp | grep -E ':(8000|8001|8002|8003|8010|8080) '
echo "=== /v1/models 8002 ==="
curl -s http://127.0.0.1:8002/v1/models | /opt/venv/bin/python -c 'import sys,json; d=json.load(sys.stdin); print([(m.get("id"), m.get("max_model_len")) for m in d.get("data",[])])'
echo "=== /v1/models 8003 ==="
curl -s http://127.0.0.1:8003/v1/models | /opt/venv/bin/python -c 'import sys,json; d=json.load(sys.stdin); print([(m.get("id"), m.get("max_model_len")) for m in d.get("data",[])])'
echo "=== gpu ==="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
echo "=== vllm procs ==="
pgrep -af 'vllm serve' | cut -c1-120
echo "=== start times ==="
for f in vllm-qwen08 vllm-nemotron; do
  echo "$f pid=$(cat /models/.run/$f.pid 2>/dev/null) start=$(cat /models/.run/$f.start 2>/dev/null) log=$(wc -l < /models/.run/$f.log 2>/dev/null) lines"
done
echo "=== free ==="
free -g | head -2
