import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision")
DATA = ROOT / "data"
q = pd.read_parquet(DATA / "evalsafe/questions.parquet")
r = pd.read_parquet(DATA / "evalsafe/run_results.parquet")

qjson = q["question_json"].map(json.loads)
vals = Counter()
for kind, j in zip(q["kind"], qjson):
    if kind == "score":
        for level in j.get("levels", []):
            vals[level.get("value")] += 1
print("score level values:", vals)
print("noul labels:", Counter(tuple(lv.get("label") for lv in j.get("levels", [])) for kind, j in zip(q["kind"], qjson) if kind == "noul"))
print("choice option counts:", Counter(len(j.get("choices", [])) for kind, j in zip(q["kind"], qjson) if kind == "choice"))

qmeta = q.set_index("question_instance_id")[["kind"]]
rr = r[r["model"].map(lambda x: "jev-1.13.0" in json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else "jev-1.13.0" in x)].copy()
print("jev rows:", len(rr))
metric_ids = defaultdict(Counter)
stored_vals = defaultdict(list)
for row in rr.to_dict(orient="records"):
    kind = qmeta.loc[row["question_instance_id"], "kind"]
    for s in row["scores"]:
        metric_ids[kind][s.get("metric_id")] += 1
        stored_vals[(kind, s.get("metric_id"))].append(s.get("value"))
for kind in metric_ids:
    print("kind", kind, "metric ids", metric_ids[kind])
    for (k, mid), vals_list in stored_vals.items():
        if k == kind:
            print("  ", mid, "n", len(vals_list), "mean", float(np.mean(vals_list)))
# Aggregate as in dataset.json unless specific metric ids.
type_means = {}
for kind in ["noul", "choice", "score"]:
    mids = metric_ids[kind]
    print("metrics for", kind, mids)
    if len(mids) == 1:
        mid = next(iter(mids))
        vals_list = stored_vals[(kind, mid)]
        type_means[kind] = float(np.mean(vals_list))
    else:
        # Choose the metric described in dataset.json: noul_intelligence/choice_intelligence or intelligence, score_agreement
        for cand in ("noul_intelligence", "choice_intelligence", "intelligence", "score_agreement"):
            if cand in mids:
                type_means[kind] = float(np.mean(stored_vals[(kind, cand)]))
                break
print("type_means", type_means)
print("overall", float(np.mean(list(type_means.values()))) if type_means else None)
meta = json.loads((DATA / "evalsafe" / "dataset.json").read_text(encoding="utf-8"))
jevmeta = next(x for x in meta["results"] if x["model"] == "typesafe/jev-1.13.0")
print("dataset.json jev", json.dumps(jevmeta, indent=1)[:1200])

# Inspect Jev raw prediction per kind
for kind in ["noul", "choice", "score"]:
    ids = set(q.loc[q["kind"] == kind, "question_instance_id"])
    row = rr[rr["question_instance_id"].isin(ids)].iloc[0]
    print(f"\nJEV row kind={kind}:")
    print("prediction:", str(row["prediction"])[:1500])
    print("scores:", str(row["scores"])[:800])
    print("consensus:", str(row["consensus"])[:800])
