#!/usr/bin/env python3
"""Persistent Windows-side bridge from WSL to the local Strata server.

WSL cannot reach the Windows loopback listener without a firewall rule, so the
decision-eval adapter (running inside WSL) starts this helper with the Windows
Python interpreter and exchanges one JSON request per line over its stdio.
Only the Windows process talks to http://127.0.0.1:18080.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="qwen4-35b-a3b-iq3-m-uncensored")
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stderr.reconfigure(encoding="utf-8")

    session = requests.Session()
    session.trust_env = False  # never route the loopback call through a proxy
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    print(
        f"[win_strata_worker] ready model={args.model} url={url}",
        file=sys.stderr,
        flush=True,
    )

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        started = time.perf_counter()
        request_id = None
        try:
            request = json.loads(raw)
            request_id = request.get("id")
            messages = request.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError("messages must be a non-empty list")
            payload = {
                "model": args.model,
                "messages": messages,
                "max_tokens": int(request.get("max_tokens") or 24),
                "temperature": float(request.get("temperature") or 0.0),
                "top_p": float(request.get("top_p") or 1.0),
                "stream": False,
            }
            response = session.post(
                url,
                json=payload,
                timeout=(15.0, args.timeout),
            )
            elapsed = time.perf_counter() - started
            if response.status_code != 200:
                result = {
                    "id": request_id,
                    "ok": False,
                    "status": response.status_code,
                    "error": f"HTTP {response.status_code}: {response.text[:2000]}",
                    "client_elapsed_s": round(elapsed, 3),
                }
            else:
                data = response.json()
                choices = data.get("choices") or []
                message = (choices[0].get("message") if choices else None) or {}
                result = {
                    "id": request_id,
                    "ok": True,
                    "status": response.status_code,
                    "content": message.get("content") or "",
                    "reasoning_content": message.get("reasoning_content") or "",
                    "finish_reason": choices[0].get("finish_reason") if choices else None,
                    "usage": data.get("usage"),
                    "timings": data.get("timings"),
                    "response_id": data.get("id"),
                    "client_elapsed_s": round(elapsed, 3),
                }
        except Exception as exc:  # noqa: BLE001 - surface the original error to WSL
            result = {
                "id": request_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "client_elapsed_s": round(time.perf_counter() - started, 3),
            }
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
