#!/usr/bin/env bash
set -u
curl -s http://localhost:8010/api/tasks -o /tmp/tasks.json
/opt/venv/bin/python - <<'PY'
import json
d = json.load(open("/tmp/tasks.json", encoding="utf-8"))
print("model:", d.get("model"), "| presets:", [p.get("id") for p in d.get("presets") or []])
print("defaults:", d.get("defaults"))
print("lm_eval:", {k: v for k, v in (d.get("lm_eval") or {}).items() if k != "prefix"})
print("--- tasks ---")
for t in d.get("tasks") or []:
    print("%-24s | off=%-5s | %-14s | chat=%-5s native=%-5s | fewshot=%s | %s" % (
        t.get("id"), t.get("official_score"), (t.get("official_task") or "")[:14],
        t.get("chat_compatible"), t.get("native_supported"), t.get("fewshot"), t.get("runner_hint")))
PY
