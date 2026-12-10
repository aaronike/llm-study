#!/usr/bin/env python3
"""Priority pass: run fast (native) tasks for the Nemotron model."""
import http.client
import json
import time

HOST, PORT = "127.0.0.1", 8010
BASE = "http://127.0.0.1:8003/v1"
MODEL = "nemotron-3.5-bolt-e2b"
TASKS = [
    ("mmlu_pro", "native", 100),
    ("ceval-valid", "native", 100),
    ("mmlu", "native", 100),
    ("gsm8k", "native", 100),
    ("ifeval", "lm_eval_chat", 50),
]


def req(method, path, body=None, timeout=120):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    data = json.dumps(body) if body is not None else None
    conn.request(method, path, data, {"Content-Type": "application/json"} if data else {})
    raw = conn.getresponse().read().decode("utf-8", "replace")
    conn.close()
    try:
        return json.loads(raw)
    except ValueError:
        return {"raw": raw}


def wait_idle():
    for _ in range(120):
        runs = req("GET", "/api/runs").get("runs") or []
        if not any(r.get("status") == "running" for r in runs):
            return
        time.sleep(5)


for task, runner, limit in TASKS:
    wait_idle()
    resp = req("POST", "/api/runs", {"task": task, "limit": limit, "thinking": False,
                                     "runner": runner, "batch_size": 4, "model_base": BASE})
    rid = resp.get("id")
    if not rid:
        print("start failed", task, resp, flush=True)
        continue
    t0 = time.time()
    while time.time() - t0 < 900:
        time.sleep(5)
        r = req("GET", "/api/runs/" + rid)
        if r.get("status") != "running":
            rows = r.get("result_rows") or []
            info = rows[0] if rows else {}
            print("%s -> %s score=%s n=%s dur=%s err=%s" % (
                task, r.get("status"), info.get("score"), info.get("samples"),
                r.get("duration_s"), str(r.get("error") or "")[:100]), flush=True)
            break
print("priority pass done")
