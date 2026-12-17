#!/usr/bin/env python3
"""Small concurrency/latency probe for the DeepSeek SystemOne adapter."""

from __future__ import annotations

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def one(index: int, base_url: str, timeout: float) -> tuple[int, float]:
    payload = {
        "model": "deepseek-v4.1-flash",
        "state": {
            "user_request": f"Request {index}: my invoice is missing from the portal.",
            "available_tools": ["billing", "operations"],
        },
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Which team should handle this ticket?",
                "criteria": {
                    "billing": "Payments and invoices",
                    "operations": "Service outages",
                },
            }
        },
    }
    started = time.monotonic()
    response = requests.post(
        base_url.rstrip("/") + "/v1/systemone",
        json=payload,
        timeout=(10, timeout),
    )
    elapsed = time.monotonic() - started
    response.raise_for_status()
    return response.status_code, elapsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8005")
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(one, i, args.base_url, args.timeout)
            for i in range(args.count)
        ]
        results = [f.result() for f in futures]
    wall = time.monotonic() - started
    latencies = [elapsed for _, elapsed in results]
    codes = {}
    for code, _ in results:
        codes[code] = codes.get(code, 0) + 1
    print(
        {
            "count": args.count,
            "concurrency": args.concurrency,
            "wall_s": round(wall, 3),
            "qps": round(args.count / wall, 3),
            "codes": codes,
            "median_s": round(statistics.median(latencies), 3),
            "max_s": round(max(latencies), 3),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
