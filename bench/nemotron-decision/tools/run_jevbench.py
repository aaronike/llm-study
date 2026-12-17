import json
import os
import sys
import time
from pathlib import Path

import jevbench as jb

MODEL_URL = os.environ.get("DECISION_ENDPOINT", "http://127.0.0.1:8004/v1/systemone")
MODEL_NAME = os.environ.get("DECISION_MODEL", "nemotron-3.5-decision-8b")
OUT = Path(
    os.environ.get(
        "JEVBENCH_OUT",
        "/mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision/results/jevbench-mini",
    )
)
REPORT_NAME = os.environ.get(
    "JEVBENCH_NAME",
    "Nemotron-3.5-Decision-8B (BF16->FP8 per-tensor, state_sees_own_question, 8K)",
)
REVISION = os.environ.get(
    "JEVBENCH_REVISION",
    "nemotron-3.5-decision-8b-online-fp8-per-tensor-accuracy-layout-v1",
)
CONCURRENCY = int(os.environ.get("JEVBENCH_CONCURRENCY", "1"))
# JevBench's engine concurrency alone does not increase in-flight calls on a
# single SystemOne URL: SystemOneHTTP.per_replica defaults to 1 and gates the
# backend with a queue. Match it to CONCURRENCY when the server can handle it.
PER_REPLICA = max(1, int(os.environ.get("JEVBENCH_PER_REPLICA", str(CONCURRENCY))))
TIMEOUT = float(os.environ.get("JEVBENCH_TIMEOUT", "600"))
MAX_REQUESTS_RAW = os.environ.get("JEVBENCH_MAX_REQUESTS", "").strip()
MAX_REQUESTS = int(MAX_REQUESTS_RAW) if MAX_REQUESTS_RAW else None
OUT.mkdir(parents=True, exist_ok=True)

backend = jb.systemone(
    MODEL_URL,
    MODEL_NAME,
    timeout=TIMEOUT,
    revision=REVISION,
    per_replica=PER_REPLICA,
)
started = time.time()
report = jb.evaluate(
    backend,
    suite="jevbench-mini",
    concurrency=CONCURRENCY,
    cache=str(OUT / "cache"),
    name=REPORT_NAME,
    progress=True,
    max_requests=MAX_REQUESTS,
)
elapsed = time.time() - started

result = report.result
(out_path := OUT / "result.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)
summary = {
    "model": MODEL_NAME,
    "endpoint": MODEL_URL,
    "suite": "jevbench-mini",
    "concurrency": CONCURRENCY,
    "per_replica": PER_REPLICA,
    "elapsed_s": elapsed,
    "overall": report.overall,
    "scores": report.scores,
    "dimensions": report.dimensions,
    "name": REPORT_NAME,
    "revision": REVISION,
    "max_requests": MAX_REQUESTS,
}
(OUT / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)
try:
    report.save(str(OUT / "report.json"))
except Exception as e:
    print("report.save failed:", repr(e), flush=True)
print("OVERALL:", json.dumps(report.overall, ensure_ascii=False, default=str), flush=True)
print("SCORES:", json.dumps(report.scores, ensure_ascii=False, default=str)[:2000], flush=True)
print("DIMENSIONS:", json.dumps(report.dimensions, ensure_ascii=False, default=str)[:2000], flush=True)
print("ELAPSED_S:", round(elapsed, 2), "OUT:", out_path, flush=True)
