import argparse
import gzip
import json
import time
from collections import Counter

import numpy as np

from common import (
    BANKING_INSTRUCTION,
    CLINC_INSTRUCTION,
    RESULTS,
    classification_payload,
    load_banking77,
    load_clinc150,
    layout_read_kwargs,
    macro_f1,
    post_systemone,
    run_many,
    save_json,
    server_label,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["banking77", "clinc150"], required=True)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tag", default="fp8-ownq-8k")
    p.add_argument("--layout", choices=["accuracy", "throughput"], default="throughput")
    p.add_argument("--criteria", choices=["descriptions", "minimal"], default="descriptions")
    args = p.parse_args()
    read_kwargs = layout_read_kwargs(args.layout)
    descriptions = args.criteria == "descriptions"

    if args.dataset == "banking77":
        items = load_banking77()
        instruction = BANKING_INSTRUCTION
        source = "https://huggingface.co/datasets/PolyAI/banking77"
    else:
        items = load_clinc150()
        instruction = CLINC_INSTRUCTION
        source = "https://huggingface.co/datasets/clinc/clinc_oos"
    if args.limit:
        items = items[: args.limit]
    label_names = items[0]["label_names"]
    name_to_label = {name: i for i, name in enumerate(label_names)}

    jobs = []
    for i, item in enumerate(items):
        state, questions = classification_payload(item["text"], label_names, instruction, descriptions=descriptions)
        jobs.append((i, (item, state, questions)))

    def worker(item, client):
        it, state, questions = item
        res = post_systemone(client, state, questions, read_kwargs=read_kwargs)
        out = {
            "ok": res.get("ok", False),
            "status": res.get("status"),
            "latency_ms": res.get("latency_ms"),
            "index": it["index"],
            "text": it["text"],
            "label": it["label"],
            "label_name": it["label_name"],
        }
        if res.get("ok"):
            try:
                ans = res["response"]["answers"]["intent"]
                pred_name = ans.get("choice")
                out["prediction"] = pred_name
                out["prediction_label"] = name_to_label.get(pred_name, -1)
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
    results = run_many(jobs, worker, args.concurrency, args.dataset)
    elapsed = time.time() - started
    answered = [r for r in results if r.get("ok") and r.get("prediction") is not None]

    y_true = [r["label"] for r in results]
    y_pred = [r["prediction_label"] if r.get("ok") and r.get("prediction_label") is not None else -1 for r in results]
    y_true_ans = [r["label"] for r in answered]
    y_pred_ans = [r["prediction_label"] for r in answered]
    summary = {
        "benchmark": args.dataset,
        "source": source,
        "n": len(results),
        "answered": len(answered),
        "errors": len(results) - len(answered),
        "label_count": len(label_names),
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))) if results else None,
        "accuracy_answered": float(np.mean(np.array(y_true_ans) == np.array(y_pred_ans))) if answered else None,
        "macro_f1_all": macro_f1(y_true, y_pred, range(len(label_names))) if results else None,
        "macro_f1_answered": macro_f1(y_true_ans, y_pred_ans, range(len(label_names))) if answered else None,
        "pred_label_counts": dict(Counter(r["prediction_label"] for r in results if r.get("ok"))),
        "concurrency": args.concurrency,
        "elapsed_s": elapsed,
        "latencies_ms": {
            "median": float(np.median([r["latency_ms"] for r in answered])) if answered else None,
            "p95": float(np.percentile([r["latency_ms"] for r in answered], 95)) if answered else None,
        },
        "layout": args.layout,
        "criteria": args.criteria,
        "protocol": "Local adaptation: classify the message with all dataset labels as choice options; metric=macro-F1 over all labels.",
        "server": server_label(
            f"vLLM 0.36.0rc1.dev146+g5807f6957; Nemotron-3.5-Decision-8B-BF16 online FP8 per-tensor; layout={args.layout}; max_model_len 12288; max_num_batched_tokens 12288"
        ),
    }

    out = RESULTS / args.dataset / args.tag
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    save_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "pred_label_counts"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
