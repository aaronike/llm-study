import gzip
import json
from pathlib import Path

base = Path(r"C:\Users\admin\Documents\llm-study\bench\nemotron-decision\results\evalsafe")


def load_preds(path):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["question_instance_id"]] = r
    return out


ind = load_preds(base / "pilot/predictions.jsonl.gz")
grp = load_preds(base / "pilot_grouped/predictions.jsonl.gz")
common = sorted(set(ind) & set(grp))
print("common", len(common), "ind", len(ind), "grp", len(grp))
changed = 0
maxdiff = 0.0
for q in common:
    a, b = ind[q], grp[q]
    pa, pb = a.get("prediction"), b.get("prediction")
    if pa != pb:
        changed += 1
        if a["kind"] == "noul":
            maxdiff = max(maxdiff, abs(pa["p_true"] - pb["p_true"]))
        elif a["kind"] == "score":
            maxdiff = max(maxdiff, abs(pa["expected_score"] - pb["expected_score"]))
        else:
            maxdiff = max(maxdiff, 1.0)
print("changed", changed, "maxdiff", maxdiff)
for q in common[:3]:
    print(q, "individual=", ind[q].get("prediction"), "grouped=", grp[q].get("prediction"))

with gzip.open(base / "pilot_grouped/case_requests.jsonl.gz", "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        c = json.loads(line)
        print("case", i, c.get("case_id"), "nq", c.get("n_questions"), "usage", c.get("usage"), "latency_ms", c.get("latency_ms"))
        if i >= 1:
            break
