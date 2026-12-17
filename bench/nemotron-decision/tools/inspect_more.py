import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision")
DATA = ROOT / "data"

q = pd.read_parquet(DATA / "evalsafe/questions.parquet")
print("=== EvalSafe question kinds ===")
print(q["kind"].value_counts().to_dict())
qj = q["question_json"].map(json.loads)
print("question_json key sets by kind:")
for kind, grp in qj.groupby(q["kind"]):
    print(kind, Counter(tuple(sorted(x.keys())) for x in grp).most_common(5))

for kind in ["noul", "choice", "score"]:
    row = q[q["kind"] == kind].iloc[0]
    print(f"\n--- EvalSafe sample kind={kind} ---")
    print("question_json:", row["question_json"][:1800])
    print("openai:", str(row["openai"])[:1200])
    print("anthropic:", str(row["anthropic"])[:1200])
    print("consensus:", str(row["consensus"])[:1200])
    print("reference_disagreement:", row["reference_disagreement"])

r = pd.read_parquet(DATA / "evalsafe/run_results.parquet")
print("\n=== EvalSafe run_results model identities ===")
models = r["model"].map(lambda x: json.dumps(x, ensure_ascii=False, sort_keys=True) if isinstance(x, (dict, list)) else str(x))
print(models.value_counts().head(15).to_dict())
mask = models.str.contains("jev-1.13", case=False, na=False)
print("jev rows:", int(mask.sum()))
if mask.any():
    rr = r[mask]
    print("jev columns sample:")
    print("resolved_model:", rr["resolved_model"].iloc[0])
    print("status:", rr["status"].value_counts().to_dict())
    print("prediction sample:", str(rr["prediction"].iloc[0])[:1200])
    print("scores sample:", str(rr["scores"].iloc[0])[:1600])
    print("consensus sample:", str(rr["consensus"].iloc[0])[:1200])

for name, path in [("banking77", DATA / "banking77/test.parquet"), ("clinc150", DATA / "clinc150/test_plus.parquet")]:
    print(f"\n=== {name} schema/metadata ===")
    t = pq.read_table(path)
    print("rows", t.num_rows, "cols", t.column_names)
    md = t.schema.metadata or {}
    for k, v in md.items():
        sv = v.decode("utf-8", errors="replace")
        print("meta", k[:200], "=", sv[:2500])
    df = t.to_pandas()
    print("label min/max/nunique", df["label"].min(), df["label"].max(), df["label"].nunique())
    print(df.head(2).to_json(orient="records", force_ascii=False)[:1200])

print("\n=== label names from READMEs ===")
for name in ["banking77", "clinc150"]:
    txt = (DATA / name / "README.md").read_text(encoding="utf-8", errors="ignore")
    print(f"--- {name} README first 2600 chars ---")
    print(txt[:2600])
