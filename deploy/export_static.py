#!/usr/bin/env python3
"""Export live console data into the static-deployable docs/ tree.

The pages under docs/ are self-contained and environment-adaptive: when they
are opened from a plain static server, docs/assets/runtime.js maps their API
calls to the JSON snapshots written by this script.  The same files are also
served by the gateway (:8000, GET /data/<file>.json) so the pages can keep
using relative `data/*.json` paths in live mode too.

What this script does
---------------------
1. snapshots the live JSON APIs used by the pages into docs/data/
     metrics, model, models, v1-models, health, overview, runs, benchmarks, tasks
   ; dict payloads also carry a `_snapshot` block (at/source/model) so static
     pages can show the snapshot time
2. keeps the page-extracted source data files as they are (they are committed
   source, not snapshots): docs/data/kvcache.json, quant.json, arch.json, strata.json
3. writes docs/index.html as a copy of docs/study.html
4. does NOT rewrite page links or generate a site/ directory — the pages are
   already flat files, and runtime.js handles the nav in static mode.

Usage (from the repo root, with gateway :8000 and eval_server :8010 running):
    python3 deploy/export_static.py        # WSL
    python deploy\\export_static.py        # Windows

When a service is unreachable the previous snapshot (if any) is preserved and
the endpoint is reported as skipped; the script exits non-zero only when no
snapshot could be refreshed at all.
"""
import datetime
import http.client
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = DOCS / "data"

# public API path, upstream port, upstream path, snapshot file
SNAPSHOTS = [
    ("/study/api/metrics", 8000, "/study/api/metrics", "metrics.json"),
    ("/study/api/model", 8000, "/study/api/model", "model.json"),
    ("/study/api/models", 8000, "/study/api/models", "models.json"),
    ("/v1/models", 8000, "/v1/models", "v1-models.json"),
    ("/api/health", 8010, "/api/health", "health.json"),
    ("/api/models", 8010, "/api/models", "model-presets.json"),
    ("/api/overview", 8010, "/api/overview", "overview.json"),
    ("/api/runs", 8010, "/api/runs", "runs.json"),
    ("/api/benchmarks", 8010, "/api/benchmarks", "benchmarks.json"),
    ("/api/tasks", 8010, "/api/tasks", "tasks.json"),
]

# Source data extracted from the pages themselves; export must never clobber
# them.  They live next to the snapshots so every page can fetch('data/x.json').
EXTRACTED = ["kvcache.json", "quant.json", "arch.json", "strata.json"]

TIMEOUT = 30


def fetch(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    try:
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, body
    finally:
        conn.close()


def write_snapshot(name, body, public_path="", extra=None):
    """Write a JSON snapshot; dict payloads get a `_snapshot` metadata block
    (ISO timestamp, source API path, associated model when detectable)."""
    try:
        data = json.loads(body.decode("utf-8"))
    except Exception:
        data = None
    if isinstance(data, dict):
        meta = {
            "at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": public_path or name,
            "generated_by": "deploy/export_static.py",
        }
        for key in ("model", "name", "default"):
            val = data.get(key)
            if isinstance(val, str) and val:
                meta["model"] = val
                break
        if extra:
            meta.update(extra)
        data["_snapshot"] = meta
        body = (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    target = DATA / name
    tmp = DATA / (name + ".tmp")
    tmp.write_bytes(body)
    os.replace(tmp, target)
    return target


def main():
    DATA.mkdir(parents=True, exist_ok=True)

    # vLLM 版本指纹：网关默认路由的 /version（当前 Decision-8B 走 0.36 nightly）
    # 以及主环境 /opt/venv 的 vllm --version（0.35.x）。失败不影响快照导出。
    vllm = {}
    try:
        status, vbody = fetch(8000, "/version")
        if status == 200:
            vllm["default"] = json.loads(vbody).get("version")
    except Exception:
        pass
    try:
        out = subprocess.check_output(["/opt/venv/bin/vllm", "--version"],
                                      stderr=subprocess.DEVNULL, timeout=30,
                                      text=True).strip().splitlines()
        if out:
            vllm["main_env"] = out[-1].strip()
    except Exception:
        pass
    extra = {"vllm": vllm} if vllm else None

    ok, skipped = 0, []
    total_bytes = 0
    for public_path, port, upstream_path, name in SNAPSHOTS:
        try:
            status, body = fetch(port, upstream_path)
            if status != 200:
                raise RuntimeError("HTTP %s" % status)
            json.loads(body)  # reject HTML/error pages
            target = write_snapshot(name, body, public_path, extra)
            ok += 1
            total_bytes += target.stat().st_size
            print("snapshot %-24s -> data/%-18s %7.1f KB" % (public_path, name, len(body) / 1024))
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            skipped.append((public_path, str(exc)))
            print("skip     %-24s (%s) — previous snapshot preserved" % (public_path, exc))

    missing = [name for name in EXTRACTED if not (DATA / name).exists()]
    for name in EXTRACTED:
        path = DATA / name
        if path.exists():
            total_bytes += path.stat().st_size
            print("keep     data/%-18s %7.1f KB (source data extracted from pages)"
                  % (name, path.stat().st_size / 1024))
        else:
            print("WARNING  data/%s missing (page-extracted source data)" % name)

    index = DOCS / "index.html"
    entry = DOCS / "study.html"
    if entry.exists():
        index.write_bytes(entry.read_bytes())
        total_bytes += index.stat().st_size
        print("entry    index.html <- study.html")
    else:
        print("WARNING  docs/study.html missing; index.html not generated")

    print("\ndocs/data ready: %d/%d snapshots refreshed, %.1f KB total"
          % (ok, len(SNAPSHOTS), total_bytes / 1024))
    if missing:
        print("missing page-extracted data: %s" % ", ".join(missing))
    if skipped:
        print("skipped endpoints: %s" % ", ".join(p for p, _ in skipped))
        if ok == 0:
            print("ERROR: no snapshot could be refreshed (gateway :8000 / eval :8010 down?)")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
