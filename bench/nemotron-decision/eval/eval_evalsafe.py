import argparse
import gzip
import json
import math
import time
from collections import defaultdict

import numpy as np

from common import (
    RESULTS,
    evalsafe_payload,
    evalsafe_target,
    jsd_base2,
    layout_read_kwargs,
    load_evalsafe,
    post_systemone,
    run_many,
    save_json,
    server_label,
)

JEV_PUBLISHED = 0.9338604228141348


def extract_answer(kind, ans):
    if kind == "noul":
        if "noul" in ans:
            return {"kind": kind, "p_true": float(ans["noul"])}
        probs = ans.get("probabilities") or {}
        return {"kind": kind, "p_true": float(probs.get("yes", 0.0))}
    if kind == "choice":
        return {"kind": kind, "probabilities": {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}}
    if kind == "score":
        return {"kind": kind, "expected_score": float(ans.get("score", 0.0)), "probabilities": ans.get("probabilities")}
    raise ValueError(kind)


def score_one(row, pred):
    kind = row["kind"]
    target = row["target"]
    if not row.get("ok") or pred is None:
        return 0.0, None
    if kind == "noul":
        p = target["p_true"]
        q = pred["p_true"]
        val = 1.0 - jsd_base2([1.0 - p, p], [1.0 - q, q])
    elif kind == "choice":
        tp = target["probabilities"]
        pp = pred["probabilities"]
        keys = sorted(set(tp) | set(pp))
        val = 1.0 - jsd_base2([tp.get(k, 0.0) for k in keys], [pp.get(k, 0.0) for k in keys])
    elif kind == "score":
        rng = target["range"]
        val = 1.0 - abs(pred["expected_score"] - target["expected_score"]) / rng if rng else 0.0
        val = min(1.0, max(0.0, val))
    else:
        raise ValueError(kind)
    return float(val), float(val)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tag", default="fp8-ownq-12k")
    p.add_argument("--layout", choices=["accuracy", "throughput"], default="throughput")
    args = p.parse_args()
    read_kwargs = layout_read_kwargs(args.layout)
    df = load_evalsafe()
    records = df.to_dict(orient="records")
    if args.limit:
        records = records[: args.limit]
    jobs = [(i, i) for i in range(len(records))]

    def worker(item, client):
        i = item
        row = records[i]
        state, questions = evalsafe_payload(row)
        res = post_systemone(client, state, questions, read_kwargs=read_kwargs)
        out = {
            "index": i,
            "case_id": row["case_id"],
            "question_instance_id": row["question_instance_id"],
            "question_id": row.get("question_id"),
            "kind": row["kind"],
            "ok": res.get("ok", False),
            "status": res.get("status"),
            "latency_ms": res.get("latency_ms"),
            "target": evalsafe_target(row),
        }
        if res.get("ok"):
            try:
                qkey = next(iter(questions))
                ans = res["response"]["answers"][qkey]
                out["answer"] = ans
                out["prediction"] = extract_answer(row["kind"], ans)
                out["usage"] = res["response"].get("usage")
            except Exception as e:
                out["ok"] = False
                out["error"] = f"response parse error: {e}"
                out["raw"] = res.get("response")
        else:
            out["error"] = res.get("error")
        return out

    started = time.time()
    results = run_many(jobs, worker, args.concurrency, "evalsafe")
    elapsed = time.time() - started

    by_kind = defaultdict(list)
    latency = []
    for row in results:
        val, _ = score_one(row, row.get("prediction"))
        row["score"] = val
        if row.get("ok"):
            latency.append(row["latency_ms"])
        by_kind[row["kind"]].append(val)
    type_means = {k: float(np.mean(v)) for k, v in by_kind.items()}
    overall = float(np.mean(list(type_means.values())))
    n = len(results)
    answered = sum(1 for r in results if r.get("ok"))
    summary = {
        "benchmark": "EvalSafe O*NET",
        "source": "https://huggingface.co/datasets/typesafeAI/evalsafe-onet",
        "n": n,
        "answered": answered,
        "errors": n - answered,
        "overall_performance": overall,
        "by_kind": type_means,
        "counts_by_kind": {k: len(v) for k, v in by_kind.items()},
        "jev_published_overall": JEV_PUBLISHED,
        "delta_vs_jev": overall - JEV_PUBLISHED,
        "concurrency": args.concurrency,
        "elapsed_s": elapsed,
        "latencies_ms": {
            "median": float(np.median(latency)) if latency else None,
            "p95": float(np.percentile(latency, 95)) if latency else None,
        },
        "layout": args.layout,
        "protocol": "EvalSafe O*NET test split (7,500 questions); consensus target; noul/choice score = 1-JSD(base 2), score = 1-|mean error|/range; overall = equal-weight mean of noul/choice/score means (failures=0).",
        "server": server_label(
            f"vLLM 0.36.0rc1.dev146+g5807f6957; Nemotron-3.5-Decision-8B-BF16 online FP8 per-tensor; layout={args.layout}; max_model_len 12288; max_num_batched_tokens 12288; tag={args.tag}"
        ),
    }
    out = RESULTS / "evalsafe" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    save_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("server",)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
