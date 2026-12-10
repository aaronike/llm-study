#!/usr/bin/env python3
"""Benchmark a vLLM endpoint: TTFT / ITL / throughput, plus greedy sample output."""
import http.client
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PROMPT = ("The quick brown fox jumps over the lazy dog while the early morning "
          "sun rises slowly over the quiet village. ") * 8


def run_one(port, model, max_tokens):
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    payload = json.dumps({
        "model": model, "prompt": PROMPT, "max_tokens": max_tokens,
        "temperature": 0, "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True},
    })
    conn.request("POST", "/v1/completions", body=payload,
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    ttft = last = None
    gaps = []
    usage = None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        obj = json.loads(body)
        if obj.get("usage"):
            usage = obj["usage"]
        ch = obj.get("choices") or []
        if ch and ch[0].get("text"):
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            else:
                gaps.append(now - last)
            last = now
    e2e = time.perf_counter() - t0
    conn.close()
    return {
        "ttft": ttft, "e2e": e2e,
        "itl": (sum(gaps) / len(gaps)) if gaps else None,
        "tokens": (usage or {}).get("completion_tokens", 0),
    }


def bench(port, model, conc, n, max_tokens):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        rows = list(pool.map(lambda _: run_one(port, model, max_tokens), range(n)))
    wall = time.perf_counter() - t0
    ok = [r for r in rows if r["ttft"]]
    ttfts = [r["ttft"] for r in ok]
    itls = [r["itl"] for r in ok if r["itl"]]
    toks = sum(r["tokens"] for r in ok)
    return {
        "wall": wall, "ok": len(ok),
        "ttft_avg": statistics.mean(ttfts), "ttft_p95": sorted(ttfts)[int(len(ttfts) * 0.95) - 1],
        "itl_avg": statistics.mean(itls) if itls else 0,
        "tokens": toks, "tps": toks / wall if wall else 0,
    }


def sample(port, model, max_tokens=48):
    payload = json.dumps({"model": model, "prompt": "Hello, vLLM!",
                          "max_tokens": max_tokens, "temperature": 0})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    conn.request("POST", "/v1/completions", body=payload,
                 headers={"Content-Type": "application/json"})
    return json.loads(conn.getresponse().read())["choices"][0]["text"]


if __name__ == "__main__":
    port = int(sys.argv[1])
    model = sys.argv[2]
    tag = sys.argv[3]

    # warmup
    run_one(port, model, 8)

    rounds = []
    for i in range(3):
        r = bench(port, model, conc=4, n=8, max_tokens=128)
        rounds.append(r)
        print(f"  round {i+1}: wall={r['wall']:.3f}s ttft={r['ttft_avg']*1000:.1f}ms "
              f"itl={r['itl_avg']*1000:.2f}ms tps={r['tps']:.0f}", flush=True)

    b1 = bench(port, model, conc=1, n=1, max_tokens=64)
    txt = sample(port, model)
    print(json.dumps({
        "tag": tag, "port": port,
        "ttft_ms": round(statistics.mean([r["ttft_avg"] for r in rounds]) * 1000, 1),
        "itl_ms": round(statistics.mean([r["itl_avg"] for r in rounds]) * 1000, 2),
        "tps": round(statistics.mean([r["tps"] for r in rounds])),
        "single_tps": round(b1["tokens"] / b1["wall"], 1),
        "sample": txt[:128],
    }, ensure_ascii=False))
