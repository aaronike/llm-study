"""Compute supplementary argmax accuracy for the local JevBench-mini run.

JevBench's official `evaluate()` returns coherence scores; the public leaderboard's
accuracy for unchanged answers can be computed from the base predictions and gold labels.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\Users\admin\Documents\llm-study\bench\nemotron-decision")
questions_path = ROOT / "source/data/jevbench-questions.jsonl"
result_path = ROOT / "results/jevbench-mini/result.json"

questions = [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
result = json.loads(result_path.read_text(encoding="utf-8"))
bases = result["bases"]

counts = Counter()
correct = Counter()
unknown = 0
missing = 0
samples = []
for q in questions:
    case = q["case_id"]
    key = q["question_key"]
    base = bases.get(case, {}).get("base")
    if base is None or key not in base:
        missing += 1
        continue
    gold = str(q["gold"])
    if gold.strip().lower() == "unknown":
        unknown += 1
        continue
    probs = base[key]
    pred = max(probs, key=lambda k: probs[k])
    counts[q["type"]] += 1
    if str(pred).lower() == gold.lower():
        correct[q["type"]] += 1
    elif len(samples) < 5:
        samples.append((case, key, q["type"], gold, pred, probs))
known = sum(counts.values())
print("base cases:", len(bases))
print("questions known-gold matched:", known, "unknown:", unknown, "missing from bases:", missing)
print("counts by type:", dict(counts))
print("correct by type:", dict(correct))
for t in counts:
    print(f"accuracy[{t}] = {correct[t]}/{counts[t]} = {correct[t]/counts[t]:.6f}")
print("accuracy_known_gold =", sum(correct.values()), "/", known, "=", sum(correct.values()) / known if known else None)
print("mismatch samples:", *samples, sep="\n")
