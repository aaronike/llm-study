import argparse
import gzip
import json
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
from eval_evalsafe import JEV_PUBLISHED, extract_answer, score_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit-cases", type=int, default=0)
    p.add_argument("--tag", default="fp8-throughput-12k-grouped")
    p.add_argument("--layout", choices=["accuracy", "throughput"], default="throughput")
    args = p.parse_args()
    read_kwargs = layout_read_kwargs(args.layout)

    df = load_evalsafe()
    records = df.to_dict(orient="records")
    by_case = {}
    for row in records:
        by_case.setdefault(row["case_id"], []).append(row)
    case_ids = list(by_case)
    if args.limit_cases:
        case_ids = case_ids[: args.limit_cases]
    jobs = [(i, (i, case_id)) for i, case_id in enumerate(case_ids)]

    def worker(item, client):
        i, case_id = item
        rows = by_case[case_id]
        state, questions = None, {}
        meta = {}
        for row in rows:
            st, qs = evalsafe_payload(row)
            if state is None:
                state = st
            qs_key = next(iter(qs))
            questions.update(qs)
            meta[qs_key] = {
                "index": None,
                "case_id": row["case_id"],
                "question_instance_id": row["question_instance_id"],
                "question_id": row.get("question_id"),
                "kind": row["kind"],
                "target": evalsafe_target(row),
            }
        res = post_systemone(client, state, questions, read_kwargs=read_kwargs)
        out = {
            "case_index": i,
            "case_id": case_id,
            "n_questions": len(questions),
            "ok": res.get("ok", False),
            "status": res.get("status"),
            "latency_ms": res.get("latency_ms"),
            "error": res.get("error"),
            "usage": (res.get("response") or {}).get("usage") if res.get("ok") else None,
        }
        if res.get("ok"):
            try:
                answers = res["response"]["answers"]
            except Exception as e:
                out["ok"] = False
                out["error"] = f"response parse error: {e}"
                return out
            out["answers"] = answers
            out["questions_meta"] = meta
            out["missing"] = [qid for qid in questions if qid not in answers]
        return out

    started = time.time()
    case_results = run_many(jobs, worker, args.concurrency, "evalsafe-cases", every=5)
    elapsed = time.time() - started

    # Flatten to per-question records; include partial details sufficient for audit.
    flat = []
    for cr in case_results:
        for qid, m in (cr.get("questions_meta") or {}).items():
            ans = (cr.get("answers") or {}).get(qid)
            rec = {
                "case_id": cr["case_id"],
                "question_instance_id": qid,
                "question_id": m["question_id"],
                "kind": m["kind"],
                "target": m["target"],
                "answer": ans,
                "ok": bool(cr.get("ok") and ans is not None),
                "case_ok": cr.get("ok"),
                "case_latency_ms": cr.get("latency_ms"),
                "case_usage": cr.get("usage"),
                "error": cr.get("error"),
            }
            if rec["ok"]:
                try:
                    rec["prediction"] = extract_answer(m["kind"], ans)
                except Exception as e:
                    rec["ok"] = False
                    rec["error"] = f"prediction parse error: {e}"
            flat.append(rec)

    # Validate expected total if not limited
    by_kind = defaultdict(list)
    for row in flat:
        val, _ = score_one(row, row.get("prediction"))
        row["score"] = val
        by_kind[row["kind"]].append(val)
    type_means = {k: float(np.mean(v)) for k, v in by_kind.items()}
    overall = float(np.mean(list(type_means.values()))) if type_means else None
    answered = sum(1 for r in flat if r.get("ok"))
    case_ok = sum(1 for c in case_results if c.get("ok"))
    summary = {
        "benchmark": "EvalSafe O*NET",
        "source": "https://huggingface.co/datasets/typesafeAI/evalsafe-onet",
        "mode": "grouped_by_case",
        "n_cases": len(case_results),
        "cases_ok": case_ok,
        "n": len(flat),
        "answered": answered,
        "errors": len(flat) - answered,
        "overall_performance": overall,
        "by_kind": type_means,
        "counts_by_kind": {k: len(v) for k, v in by_kind.items()},
        "jev_published_overall": JEV_PUBLISHED,
        "delta_vs_jev": overall - JEV_PUBLISHED if overall is not None else None,
        "concurrency": args.concurrency,
        "elapsed_s": elapsed,
        "case_latency_ms": {
            "median": float(np.median([c["latency_ms"] for c in case_results if c.get("ok")])) if case_ok else None,
            "p95": float(np.percentile([c["latency_ms"] for c in case_results if c.get("ok")], 95)) if case_ok else None,
        },
        "layout": args.layout,
        "protocol": "EvalSafe O*NET test split; questions grouped by document/case (shared state); consensus target; noul/choice = 1-JSD(base 2), score = 1-|mean error|/range; overall = equal-weight mean of type means (failures=0).",
        "server": server_label(
            f"vLLM 0.36.0rc1.dev146+g5807f6957; Nemotron-3.5-Decision-8B-BF16 online FP8 per-tensor; layout={args.layout}; max_model_len 12288; max_num_batched_tokens 12288"
        ),
    }
    out = RESULTS / "evalsafe" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in flat:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    with gzip.open(out / "case_requests.jsonl.gz", "wt", encoding="utf-8") as f:
        for c in case_results:
            f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")
    save_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
