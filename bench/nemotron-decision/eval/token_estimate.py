import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from common import (
    BANKING_INSTRUCTION,
    CLINC_INSTRUCTION,
    DATA,
    RESULTS,
    classification_payload,
    evalsafe_payload,
    load_banking77,
    load_clinc150,
    load_evalsafe,
    load_when2call,
    w2c_payload,
)

TOKENIZER_PATH = "/models/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)


def count_tokens(state, questions):
    text = json.dumps({"state": state, "questions": questions}, ensure_ascii=False)
    # Server adds the fixed system prefix / template (~100 tokens).
    return len(tok(text, add_special_tokens=False).input_ids) + 100


def report(name, lengths, limit=8191):
    a = np.asarray(lengths)
    print(f"\n=== {name}: n={len(a)} ===")
    print(
        "min/median/p90/p95/p99/max:",
        int(a.min()),
        int(np.median(a)),
        int(np.percentile(a, 90)),
        int(np.percentile(a, 95)),
        int(np.percentile(a, 99)),
        int(a.max()),
    )
    for lim in (4096, 7500, limit, 12288, 16384, 32768):
        print(f"  > {lim}: {int((a > lim).sum())}")
    return {
        "n": int(len(a)),
        "min": int(a.min()),
        "median": int(np.median(a)),
        "p90": int(np.percentile(a, 90)),
        "p95": int(np.percentile(a, 95)),
        "p99": int(np.percentile(a, 99)),
        "max": int(a.max()),
        "counts_over": {str(lim): int((a > lim).sum()) for lim in (4096, 7500, limit, 12288, 16384, 32768)},
    }


summary = {}

started = time.time()
lengths = []
over = []
for row in load_when2call():
    state, questions, meta = w2c_payload(row)
    n = count_tokens(state, questions)
    lengths.append(n)
    if n > 8191:
        over.append((meta.get("index"), meta.get("source_id"), n))
summary["when2call"] = report("When2Call", lengths)
summary["when2call"]["over_8191_examples"] = over[:10]
print("elapsed", round(time.time() - started, 1), flush=True)

started = time.time()
qs = load_evalsafe()
lengths_by_kind = defaultdict(list)
over = []
for row in qs.to_dict(orient="records"):
    state, questions = evalsafe_payload(row)
    n = count_tokens(state, questions)
    lengths_by_kind[row["kind"]].append(n)
    if n > 8191:
        over.append((row["question_instance_id"], row["kind"], n))
summary["evalsafe"] = {}
all_lengths = []
for kind, vals in lengths_by_kind.items():
    summary["evalsafe"][kind] = report(f"EvalSafe {kind}", vals)
    all_lengths.extend(vals)
summary["evalsafe"]["all"] = report("EvalSafe all", all_lengths)
summary["evalsafe"]["over_8191_examples"] = over[:15]
print("elapsed", round(time.time() - started, 1), flush=True)

for name, loader, instruction in [
    ("banking77", load_banking77, BANKING_INSTRUCTION),
    ("clinc150", load_clinc150, CLINC_INSTRUCTION),
]:
    started = time.time()
    items = loader()
    names = items[0]["label_names"]
    lengths = []
    for item in items:
        state, questions = classification_payload(item["text"], names, instruction)
        lengths.append(count_tokens(state, questions))
    summary[name] = report(name, lengths)
    print("elapsed", round(time.time() - started, 1), flush=True)

out = RESULTS / "token_estimates.json"
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nwrote", out)
