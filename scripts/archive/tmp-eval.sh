#!/usr/bin/env bash
# 提交评测并轮询到结束
# 用法: bash tmp-eval.sh <tag> <task> <limit> <base> <thinking> <runner> <batch>
set -u
TAG=${1:?tag}
TASK=${2:?task}
LIMIT=${3:?limit}
BASE=${4:?base}
THINKING=${5:-false}
RUNNER=${6:-native}
BATCH=${7:-4}
BODY=$(printf '{"task":"%s","limit":%s,"thinking":%s,"runner":"%s","batch_size":%s,"model_base":"%s"}' \
  "$TASK" "$LIMIT" "$THINKING" "$RUNNER" "$BATCH" "$BASE")
echo "[submit] $BODY"
HTTP=$(curl -s -w '\n%{http_code}' -X POST http://127.0.0.1:8010/api/runs \
  -H 'Content-Type: application/json' -d "$BODY")
CODE=$(echo "$HTTP" | tail -n1)
RESP=$(echo "$HTTP" | sed '$d')
echo "[submit] http=$CODE"
echo "$RESP" > "/tmp/eval-${TAG}-submit.json"
RID=$(echo "$RESP" | /opt/venv/bin/python -c 'import sys,json; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)
if [ -z "$RID" ]; then echo "[submit] FAILED: $RESP"; exit 1; fi
echo "[submit] run_id=$RID"

START=$(date +%s)
while true; do
  NOW=$(date +%s); EL=$((NOW - START))
  curl -s "http://127.0.0.1:8010/api/runs/${RID}" -o /tmp/eval-${TAG}-last.json
  /opt/venv/bin/python - "$RID" "/tmp/eval-${TAG}-last.json" "$EL" <<'PY'
import json, sys
rid, path, el = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(path, encoding="utf-8"))
st = d.get("status")
pr = d.get("progress") or {}
print(f"[{el:5d}s] {rid} status={st} phase={pr.get('phase')} pct={pr.get('percent')} "
      f"done={pr.get('done')}/{pr.get('total')} cur={pr.get('current_task')} src={pr.get('source')}")
if st != "running":
    print("=== FINISHED ===")
    print("duration_s:", d.get("duration_s"), "error:", d.get("error"))
    for row in d.get("result_rows") or []:
        print("ROW", json.dumps(row, ensure_ascii=False))
    print("params:", json.dumps(d.get("params"), ensure_ascii=False))
    print("model:", json.dumps(d.get("model"), ensure_ascii=False))
PY
  /opt/venv/bin/python -c "
import json,sys
d=json.load(open('/tmp/eval-${TAG}-last.json',encoding='utf-8'))
sys.exit(0 if d.get('status')=='running' else 1)" || break
  if [ "$EL" -gt 2400 ]; then echo "[poll] timeout 2400s"; break; fi
  sleep 4
done
cp /tmp/eval-${TAG}-last.json "/models/.run/eval-${TAG}.json" 2>/dev/null || true
echo "[done] saved /models/.run/eval-${TAG}.json"
