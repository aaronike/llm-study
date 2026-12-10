#!/usr/bin/env python3
"""Compare greedy generations of the bf16 and fp8 instances on several prompts."""
import http.client
import json

PROMPTS = [
    "Hello, vLLM!",
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time",
]


def gen(port, model, prompt, n=32):
    payload = json.dumps({"model": model, "prompt": prompt, "max_tokens": n,
                          "temperature": 0, "seed": 0})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    conn.request("POST", "/v1/completions", body=payload,
                 headers={"Content-Type": "application/json"})
    return json.loads(conn.getresponse().read())["choices"][0]["text"]


for p in PROMPTS:
    a = gen(8001, "smollm2-135m", p)
    b = gen(8002, "smollm2-135m-fp8", p)
    same = "SAME" if a == b else "DIFF"
    print(f"[{same}] prompt={p!r}")
    print(f"   bf16: {a!r}")
    if a != b:
        print(f"   fp8 : {b!r}")
