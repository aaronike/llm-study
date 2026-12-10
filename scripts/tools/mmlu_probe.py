#!/usr/bin/env python3
"""Independent MMLU-Pro probe against the local vLLM (Qwen3.5-9B).

Usage: mmlu_probe.py [n] [nothink|think] [concurrency]
Prints accuracy and a few sample answers, for cross-checking the eval harness.
"""
import http.client
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

BASE_URL = ("127.0.0.1", 8001)
MODEL = "qwen3.5-9b"
DATA = "/models/datasets/mmlu_pro_test.parquet"
LETTERS = "ABCDEFGHIJ"


def build_prompt(row):
    opts = list(row["options"])
    lines = [f"The following is a multiple choice question about {row['category']}.", ""]
    lines.append(row["question"])
    lines.append("")
    for i, opt in enumerate(opts):
        lines.append(f"{LETTERS[i]}. {opt}")
    lines.append("")
    lines.append("Reply with the final answer only in the format: ANSWER: $LETTER")
    return "\n".join(lines)


def ask(row, thinking, max_tokens):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": build_prompt(row)}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    conn = http.client.HTTPConnection(*BASE_URL, timeout=600)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(payload),
                 {"Content-Type": "application/json"})
    resp = json.loads(conn.getresponse().read())
    conn.close()
    text = resp["choices"][0]["message"].get("content") or ""
    usage = resp.get("usage", {})
    m = re.findall(r"ANSWER\s*[:：]\s*([A-J])", text.upper())
    if not m:
        m = re.findall(r"\b([A-J])\b", text.strip().upper()[-40:])
    pred = m[-1] if m else None
    return {
        "pred": pred,
        "gold": LETTERS[row["answer_index"]],
        "text": text,
        "sec": time.perf_counter() - t0,
        "tokens": usage.get("completion_tokens", 0),
    }


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    mode = sys.argv[2] if len(sys.argv) > 2 else "nothink"
    conc = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    thinking = mode == "think"

    df = pd.read_parquet(DATA)
    random.seed(42)
    rows = df.sample(n=n, random_state=42).to_dict("records")

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        results = list(pool.map(lambda r: ask(r, thinking, 1500 if thinking else 512), rows))
    wall = time.perf_counter() - t0

    correct = [r for r in results if r["pred"] == r["gold"]]
    acc = len(correct) / len(results) * 100
    avg_sec = sum(r["sec"] for r in results) / len(results)
    avg_tok = sum(r["tokens"] for r in results) / len(results)
    print(f"mode={mode} n={n} conc={conc} accuracy={acc:.1f}% ({len(correct)}/{len(results)})")
    print(f"wall={wall:.1f}s avg_per_question={avg_sec:.1f}s avg_tokens={avg_tok:.0f} "
          f"effective_tps={sum(r['tokens'] for r in results)/wall:.1f}")
    print("\n--- misses ---")
    for r in results:
        if r["pred"] != r["gold"]:
            print(f"  pred={r['pred']} gold={r['gold']} :: {r['text'][-160:]!r}")


if __name__ == "__main__":
    main()
