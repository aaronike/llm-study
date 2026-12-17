import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision")
q = pd.read_parquet(ROOT / "data/evalsafe/questions.parquet")
sets = Counter()
examples = {}
for _, row in q[q["kind"] == "score"].iterrows():
    lv = json.loads(row["question_json"]).get("levels", [])
    vals = tuple(sorted(l.get("value") for l in lv))
    sets[vals] += 1
    examples.setdefault(vals, row["question_instance_id"])
print("score level value sets:")
for k, v in sets.most_common(20):
    print(k, v, "example", examples[k])

r = pd.read_parquet(ROOT / "data/evalsafe/run_results.parquet")
mask = r["model"].map(lambda x: "jev-1.13.0" in (x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)))
rr = r[mask]
qq = q.set_index("question_instance_id")
diffs = []
bad = 0
weird = 0
for row in rr.to_dict(orient="records"):
    qi = qq.loc[row["question_instance_id"]]
    if qi["kind"] != "score":
        continue
    qj = json.loads(qi["question_json"])
    levels = sorted(qj["levels"], key=lambda x: x["value"])
    consensus = row["consensus"]
    pred = row["prediction"]
    tgt = consensus["expected_score"]
    predmean = pred["expected_score"]
    rng = max(l["value"] for l in levels) - min(l["value"] for l in levels)
    calc = 1 - abs(predmean - tgt) / rng
    stored = next(s["value"] for s in row["scores"] if s["metric_id"] == "score_agreement")
    diffs.append(calc - stored)
    if abs(calc - stored) > 1e-6:
        bad += 1
    vals = tuple(sorted(l["value"] for l in levels))
    if vals != tuple(range(len(vals))):
        weird += 1
print("score agreement check: n", len(diffs), "max_abs_diff", max(abs(x) for x in diffs), "bad", bad, "weird_level_sets", weird)
