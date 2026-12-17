import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path("/mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision")
DATA = ROOT / "data"

# Official leaderboard counts/details for selected benchmarks
idx = json.loads((ROOT / "source/data/jev-space-index.json").read_text(encoding="utf-8"))
jev = idx["jev"]
nem = next(m for m in idx["models"] if "Nemotron-3.5-Decision" in (m.get("name") or ""))
print("=== Decision Index benchmark results (JEV / NEM) ===")
for bid in ["1", "3", "4", "5", "62"]:
    for label, obj in [("JEV", jev), ("NEM", nem)]:
        r = (obj.get("results") or {}).get(bid)
        b = obj.get("benchmarks", {}).get(bid)
        print(bid, label, "result=", json.dumps(r, ensure_ascii=False)[:500])
        print("   benchmark=", json.dumps(b, ensure_ascii=False)[:300])

print("\n=== When2Call MCQ ===")
w2c = [json.loads(l) for l in (DATA / "when2call/when2call_test_mcq.jsonl").open(encoding="utf-8") if l.strip()]
print("rows", len(w2c))
print("correct_answer counts", Counter(r.get("correct_answer") for r in w2c))
print("option counts", Counter(len(r.get("answers") or {}) for r in w2c))
print("sources", Counter(r.get("source") for r in w2c))
print("first answers keys", list(w2c[0].get("answers", {}).keys()))
print("first tools count", len(w2c[0].get("tools") or []))
chars = sorted(len(json.dumps(r.get("tools"), ensure_ascii=False)) + len(r.get("question", "")) for r in w2c)
print("approx chars min/median/p90/p99/max", chars[0], chars[len(chars)//2], chars[int(len(chars)*0.9)], chars[int(len(chars)*0.99)], chars[-1])

print("\n=== EvalSafe questions ===")
q = pd.read_parquet(DATA / "evalsafe/questions.parquet")
print("shape", q.shape)
print("columns", list(q.columns))
print("dtypes", q.dtypes.to_dict())
for col in q.columns:
    try:
        print("col", col, "nunique", q[col].nunique(dropna=False))
    except Exception as e:
        print("col", col, "nunique err", e)
print("first row", json.dumps(q.iloc[0].to_dict(), ensure_ascii=False, default=str)[:4000])
print("second row", json.dumps(q.iloc[1].to_dict(), ensure_ascii=False, default=str)[:4000])
print("types", q["type"].value_counts().to_dict() if "type" in q else None)

print("\n=== EvalSafe cases ===")
c = pd.read_parquet(DATA / "evalsafe/cases.parquet")
print("shape", c.shape, "columns", list(c.columns))
print(json.dumps(c.iloc[0].to_dict(), ensure_ascii=False, default=str)[:2500])

print("\n=== EvalSafe run_results sample ===")
r = pd.read_parquet(DATA / "evalsafe/run_results.parquet")
print("shape", r.shape, "columns", list(r.columns))
print("models", r["model"].dropna().unique().tolist() if "model" in r else None)
jev_rows = r[r["model"] == "typesafe/jev-1.13.0"] if "model" in r else None
if jev_rows is not None:
    print("jev rows", jev_rows.shape)
    print("jev first row", json.dumps(jev_rows.iloc[0].to_dict(), ensure_ascii=False, default=str)[:3500])

print("\n=== Banking77 test ===")
b = pd.read_parquet(DATA / "banking77/test.parquet")
print("shape", b.shape, "columns", list(b.columns))
print(b.head(3).to_json(orient="records", ensure_ascii=False)[:1500])
for col in b.columns:
    print("col", col, "nunique", b[col].nunique())

print("\n=== CLINC150 plus test ===")
c = pd.read_parquet(DATA / "clinc150/test_plus.parquet")
print("shape", c.shape, "columns", list(c.columns))
print(c.head(3).to_json(orient="records", ensure_ascii=False)[:1500])
for col in c.columns:
    print("col", col, "nunique", c[col].nunique())

print("\n=== README labels (banking77 head) ===")
bank_readme = (DATA / "banking77/README.md").read_text(encoding="utf-8", errors="ignore")
i = bank_readme.find("label")
print(bank_readme[:2500])
print("\n=== README labels (clinc head) ===")
clinc_readme = (DATA / "clinc150/README.md").read_text(encoding="utf-8", errors="ignore")
print(clinc_readme[:3000])
