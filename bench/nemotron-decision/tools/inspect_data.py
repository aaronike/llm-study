import json
from pathlib import Path

root = Path(r"C:\Users\admin\Documents\llm-study\bench\nemotron-decision\data")
print("=== When2Call README (selected) ===")
readme = (root / "when2call" / "README.md").read_text(encoding="utf-8", errors="replace")
print(readme[:3500])

for name in ["when2call_test_mcq.jsonl", "when2call_test_llm_judge.jsonl"]:
    p = root / "when2call" / name
    print(f"\n=== {name} size={p.stat().st_size} ===")
    n = 0
    first = None
    keys = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if first is None:
                first = row
            n += 1
            for k in row:
                keys[k] = keys.get(k, 0) + 1
    print("rows:", n, "keys:", keys)
    print("first row JSON (truncated):", json.dumps(first, ensure_ascii=False)[:2500])

print("\n=== EvalSafe dataset.json ===")
meta = json.loads((root / "evalsafe" / "dataset.json").read_text(encoding="utf-8"))
print(json.dumps(meta, ensure_ascii=False, indent=1)[:5000])

try:
    import pandas as pd
    print("\n=== EvalSafe questions schema/sample ===")
    q = pd.read_parquet(root / "evalsafe" / "questions.parquet")
    print(q.shape, list(q.columns))
    print(q.head(2).to_json(orient="records", force_ascii=False)[:3000])
    print("\n=== EvalSafe cases schema/sample ===")
    c = pd.read_parquet(root / "evalsafe" / "cases.parquet")
    print(c.shape, list(c.columns))
    print(c.head(1).to_json(orient="records", force_ascii=False)[:1500])
    print("\n=== EvalSafe run_results schema/sample ===")
    r = pd.read_parquet(root / "evalsafe" / "run_results.parquet")
    print(r.shape, list(r.columns))
    print(r.head(2).to_json(orient="records", force_ascii=False)[:2000])
except Exception as e:
    print("pandas inspection failed:", repr(e))
