#!/usr/bin/env python3
"""Nemotron loglik tasks with explicit local tokenizer path."""
import http.client
import json
import time

HOST, PORT = "127.0.0.1", 8010
BASE = "http://127.0.0.1:8003/v1"
TOK = "/models/Nemotron-3.5-Bolt-E2B-BF16"
TASKS = ["hellaswag", "arc_challenge", "winogrande", "truthfulqa_mc2",
         "include_base_44_chinese"]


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


for task in TASKS:
    for _ in range(120):
        runs = req("GET", "/api/runs").get("runs") or []
        if not any(r.get("status") == "running" for r in runs):
            break
        time.sleep(5)
    resp = req("POST", "/api/runs", {
        "task": task, "limit": 50, "thinking": False,
        "runner": "lm_eval_completions", "apply_chat_template": False,
        "batch_size": 4, "model_base": BASE, "tokenizer": TOK,
    })
    rid = resp.get("id")
    if not rid:
        print(task, "start failed:", str(resp)[:200], flush=True)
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
print("done")
