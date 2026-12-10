#!/usr/bin/env bash
# 简单吞吐/延迟测试：每端口 3 次 chat（max_tokens=64），记录延迟与 tokens/s
set -u
bench() {
  local port=$1 model=$2 name=$3
  echo "=== $name :$port ==="
  for i in 1 2 3; do
    local t0=$(date +%s%N)
    curl -s -X POST "http://127.0.0.1:${port}/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"${model}\",\"messages\":[{\"role\":\"user\",\"content\":\"用一句话说明什么是显存。\"}],\"max_tokens\":64,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
      -o /tmp/bench-${port}-${i}.json
    local t1=$(date +%s%N)
    /opt/venv/bin/python - "$port" "$i" "$(( (t1-t0)/1000000 ))" <<'PY'
import json, sys
port, i, ms = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(f"/tmp/bench-{port}-{i}.json", encoding="utf-8"))
u = d.get("usage", {})
ct = u.get("completion_tokens") or 0
print(f"  req{i}: {ms} ms, completion_tokens={ct}, tok/s={ct/(ms/1000):.1f}" if ms else "")
PY
  done
}
bench 8002 qwen3.5-0.8b "Qwen3.5-0.8B"
bench 8003 nemotron-3.5-bolt-e2b "Nemotron-3.5-Bolt-E2B"
echo "=== gpu after bench ==="
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "=== :8000 gateway health (not modified) ==="
curl -s -o /dev/null -w 'GET :8000/ -> %{http_code}\n' http://127.0.0.1:8000/ || true
curl -s -o /dev/null -w 'GET :8080/ -> %{http_code}\n' http://127.0.0.1:8080/ || true
curl -s -o /dev/null -w 'GET :8010/api/tasks -> %{http_code}\n' http://127.0.0.1:8010/api/tasks || true
