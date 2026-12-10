#!/usr/bin/env python3
"""Compare HellaSwag accuracy: raw-loglik (lm_eval) vs chat-formatted prompting.

Purpose: show that the low loglik scores of an instruction-tuned model are an
evaluation-protocol artifact, not necessarily a model-capability gap.
"""
import http.client
import json
import os
import random
import re
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from datasets import load_dataset  # noqa: E402

MODELS = [
    ("http://127.0.0.1:8002/v1", "qwen3.5-0.8b", "Qwen3.5-0.8B"),
    ("http://127.0.0.1:8003/v1", "nemotron-3.5-bolt-e2b", "Nemotron-E2B"),
]
N = 60


def chat(base_host, model, prompt, thinking=False, max_tokens=16):
    host = base_host.replace("http://", "").replace("/v1", "")
    h, p = host.split(":")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    conn = http.client.HTTPConnection(h, int(p), timeout=300)
    conn.request("POST", "/v1/chat/completions", json.dumps(body),
                 {"Content-Type": "application/json"})
    raw = conn.getresponse().read().decode()
    conn.close()
    obj = json.loads(raw)
    return obj["choices"][0]["message"].get("content") or ""


def main():
    ds = load_dataset("Rowan/hellaswag", split="validation")
    random.seed(7)
    idxs = random.sample(range(len(ds)), N)

    for base, model, label in MODELS:
        ok = 0
        t0 = time.time()
        for i in idxs:
            row = ds[i]
            ctx = row["ctx"]
            endings = row["endings"]
            gold = int(row["label"])
            lines = [
                "Pick the most plausible continuation for the context below.",
                "Answer with ONLY the letter A, B, C or D.",
                "",
                f"Context: {ctx}",
                "",
            ]
            for j, e in enumerate(endings):
                lines.append(f"{chr(65+j)}. {e}")
            lines.append("")
            lines.append("Answer:")
            out = chat(base, model, "\n".join(lines), thinking=False, max_tokens=16)
            m = re.search(r"\b([ABCD])\b", out.upper())
            pred = ord(m.group(1)) - 65 if m else -1
            ok += int(pred == gold)
        print("%-16s chat-format HellaSwag acc = %.0f%% (%d/%d) in %.0fs"
              % (label, ok / N * 100, ok, N, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
