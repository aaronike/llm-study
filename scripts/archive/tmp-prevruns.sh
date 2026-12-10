#!/usr/bin/env bash
set -u
cd /mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/eval_runs
/opt/venv/bin/python - <<'PY'
import json, glob, os
fs = sorted(glob.glob("*.json"))
for f in fs[-4:]:
    d = json.load(open(f))
    print("=" * 70)
    print(f, "| status:", d.get("status"), "| duration_s:", d.get("duration_s"))
    print("model:", json.dumps(d.get("model"), ensure_ascii=False))
    p = d.get("params") or {}
    print("params:", json.dumps({k: p.get(k) for k in ("task", "limit", "runner", "thinking", "num_fewshot")}, ensure_ascii=False))
    for r in d.get("result_rows") or []:
        print("row:", json.dumps(r, ensure_ascii=False)[:400])
PY
echo "--- last log tail ---"
for f in $(ls -t *.log 2>/dev/null | head -2); do echo "## $f"; tail -n 6 "$f" | cut -c1-200; done
