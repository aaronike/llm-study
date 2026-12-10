#!/usr/bin/env python3
"""TPS sweep: concurrency scaling + prefix-cache effect on the live endpoint."""
import http.client
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

HOST, PORT = "127.0.0.1", 8001
MODEL = "qwen3.5-9b"
PROMPT = ("The quick brown fox jumps over the lazy dog while the early morning "
          "sun rises slowly over the quiet village. ") * 4


def one(prompt, max_tokens=128):
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(HOST, PORT, timeout=600)
    body = json.dumps({"model": MODEL, "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0, "ignore_eos": True, "stream": True,
                       "stream_options": {"include_usage": True}})
    conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    ttft = None
    n = 0
    usage = None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        s = line[5:].strip()
        if s == "[DONE]":
            break
        o = json.loads(s)
        if o.get("usage"):
            usage = o["usage"]
        ch = o.get("choices") or []
        if ch and ch[0].get("text"):
            if ttft is None:
                ttft = time.perf_counter() - t0
            n += 1
    e2e = time.perf_counter() - t0
    conn.close()
    return {"ttft": ttft, "e2e": e2e,
            "tokens": (usage or {}).get("completion_tokens", n)}


print("=== 并发扫描（128 输出 token，短 prompt）===")
print(f"{'conc':>4} {'reqs':>5} {'wall':>7} {'TPS':>7} {'TTFT_ms':>8} {'隔流tok/s':>10}")
for conc in (1, 2, 4, 8, 16):
    n_req = max(conc, 8)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        rows = list(pool.map(lambda _: one(PROMPT), range(n_req)))
    wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in rows)
    ttfts = [r["ttft"] for r in rows if r["ttft"]]
    per_stream = statistics.mean([r["tokens"] / r["e2e"] for r in rows])
    print(f"{conc:>4} {n_req:>5} {wall:>6.2f}s {toks/wall:>7.1f} "
          f"{statistics.mean(ttfts)*1000:>8.0f} {per_stream:>10.1f}")

print("\n=== 前缀缓存效果（同一 prompt 连发 3 次）===")
for i in range(3):
    r = one(PROMPT, 32)
    print(f"  call {i+1}: TTFT={r['ttft']*1000:6.0f} ms  e2e={r['e2e']:.2f}s  tok={r['tokens']}")
