#!/usr/bin/env python3
"""Sequentially run representative evals for both deployed models."""
import http.client
import json
import time

BASE = ("127.0.0.1", 8010)
JOBS = [
    ("http://127.0.0.1:8002/v1", "ceval-valid", 100),
    ("http://127.0.0.1:8002/v1", "mmlu_pro", 100),
    ("http://127.0.0.1:8003/v1", "ceval-valid", 100),
    ("http://127.0.0.1:8003/v1", "mmlu_pro", 100),
]


def post(body):
    conn = http.client.HTTPConnection(*BASE, timeout=60)
    conn.request("POST", "/api/runs", json.dumps(body), {"Content-Type": "application/json"})
    return conn.getresponse().read().decode()


def get(path):
    conn = http.client.HTTPConnection(*BASE, timeout=60)
    conn.request("GET", path)
    return json.loads(conn.getresponse().read().decode())


for base, task, limit in JOBS:
    body = {"task": task, "limit": limit, "thinking": False, "runner": "native",
            "batch_size": 4, "model_base": base}
    try:
        resp = json.loads(post(body))
    except Exception as e:
        print("POST failed:", e, body)
        continue
    rid = resp.get("id")
    print(f"started {rid} {task} limit={limit} @ {base}", flush=True)
    for _ in range(120):
        time.sleep(3)
        try:
            r = get("/api/runs/" + rid)
        except Exception:
            continue
        if r.get("status") != "running":
            rows = r.get("result_rows") or []
            info = rows[0] if rows else {}
            print(f"  -> {r.get('status')} {r.get('duration_s')}s "
                  f"score={info.get('score')} n={info.get('samples')} "
                  f"official={info.get('official_score')}", flush=True)
            break
    else:
        print("  -> TIMEOUT", flush=True)
print("done")
