#!/usr/bin/env bash
# 冒烟：POST /v1/chat/completions，中文问题，max_tokens=32
# 用法: bash tmp-smoke.sh <port> <model>
set -u
PORT=${1:?port}
MODEL=${2:?model}
T0=$(date +%s%N)
curl -sS -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"你好，请用一句话介绍你自己。\"}],\"max_tokens\":32,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
  > "/tmp/smoke-${PORT}.json" 2>"/tmp/smoke-${PORT}.err"
RC=$?
T1=$(date +%s%N)
MS=$(( (T1 - T0) / 1000000 ))
echo "curl rc=$RC latency_ms=$MS"
echo "--- /tmp/smoke-${PORT}.json (first 1500 chars) ---"
head -c 1500 "/tmp/smoke-${PORT}.json"; echo
echo "--- parsed ---"
/opt/venv/bin/python - "$PORT" <<'PY'
import json, sys
port = sys.argv[1]
try:
    d = json.load(open(f"/tmp/smoke-{port}.json", encoding="utf-8"))
except Exception as e:
    print("JSON parse failed:", e)
    sys.exit(1)
if "choices" in d:
    msg = d["choices"][0].get("message", {})
    print("model:", d.get("model"))
    print("content:", repr(msg.get("content")))
    print("reasoning:", repr((msg.get("reasoning_content") or "")[:200]))
    print("finish_reason:", d["choices"][0].get("finish_reason"))
    print("usage:", d.get("usage"))
else:
    print("NO choices; keys:", list(d)[:10])
    print(json.dumps(d, ensure_ascii=False)[:800])
PY
