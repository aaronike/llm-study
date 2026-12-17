import argparse
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import (
    RESULTS,
    layout_read_kwargs,
    load_when2call,
    post_systemone,
    run_many,
    save_json,
    server_label,
    w2c_payload,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tag", default="fp8-ownq-8k")
    p.add_argument("--layout", choices=["accuracy", "throughput"], default="throughput")
    args = p.parse_args()
    read_kwargs = layout_read_kwargs(args.layout)

    rows = load_when2call()
    if args.limit:
        rows = rows[: args.limit]
    jobs = []
    for i, row in enumerate(rows):
        state, questions, meta = w2c_payload(row)
        jobs.append((i, (state, questions, meta)))

    def worker(item, client):
        state, questions, meta = item
        res = post_systemone(client, state, questions, read_kwargs=read_kwargs)
        out = {
            "ok": res.get("ok", False),
            "status": res.get("status"),
            "latency_ms": res.get("latency_ms"),
            **meta,
        }
        if res.get("ok"):
            try:
                ans = res["response"]["answers"]["action"]
                out["prediction"] = ans.get("choice")
                out["confidence"] = ans.get("confidence")
                out["probabilities"] = ans.get("probabilities")
                out["usage"] = res["response"].get("usage")
            except Exception as e:
                out["ok"] = False
                out["error"] = f"response parse error: {e}"
                out["raw"] = res.get("response")
        else:
            out["error"] = res.get("error")
        return out

    started = time.time()
    results = run_many(jobs, worker, args.concurrency, "when2call")
    elapsed = time.time() - started

    answered = [r for r in results if r.get("ok") and r.get("prediction") is not None]
    correct_all = sum(1 for r in results if r.get("prediction") == r.get("target"))
    correct_answered = sum(1 for r in answered if r.get("prediction") == r.get("target"))
    by_source = defaultdict(lambda: {"n": 0, "correct": 0, "answered": 0})
    for r in results:
        s = by_source[str(r.get("source"))]
        s["n"] += 1
        if r.get("ok") and r.get("prediction") is not None:
            s["answered"] += 1
            if r.get("prediction") == r.get("target"):
                s["correct"] += 1
    by_source = {
        k: {
            **v,
            "accuracy": v["correct"] / v["n"] if v["n"] else None,
            "accuracy_answered": v["correct"] / v["answered"] if v["answered"] else None,
        }
        for k, v in by_source.items()
    }
    summary = {
        "benchmark": "When2Call (mcq test)",
        "source": "https://huggingface.co/datasets/nvidia/When2Call",
        "n": len(results),
        "answered": len(answered),
        "errors": len(results) - len(answered),
        "correct": correct_all,
        "accuracy": correct_all / len(results) if results else None,
        "accuracy_answered": correct_answered / len(answered) if answered else None,
        "by_source": by_source,
        "concurrency": args.concurrency,
        "elapsed_s": elapsed,
        "latencies_ms": {
            "median": float(np.median([r["latency_ms"] for r in answered])) if answered else None,
            "p95": float(np.percentile([r["latency_ms"] for r in answered], 95)) if answered else None,
        },
        "layout": args.layout,
        "protocol": "Local adaptation: state={user_request, available_tools}; 4-way choice over the dataset's answers; target=correct_answer.",
        "server": server_label(
            f"vLLM 0.36.0rc1.dev146+g5807f6957; Nemotron-3.5-Decision-8B-BF16 online FP8 per-tensor; layout={args.layout}; max_model_len 12288; max_num_batched_tokens 12288"
        ),
    }

    out = RESULTS / "when2call" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    save_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
