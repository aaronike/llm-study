#!/usr/bin/env python3
"""Probe the OpenCode Go DeepSeek V4.1 Flash chat endpoint (Windows or WSL Python).

Usage:
    python probe_deepseek.py --key-file /path/to/opencode-go.api_key

The probe sends two small requests:
  1. no "thinking" field, to observe the default behavior;
  2. thinking.type=disabled, the setting used for the decision evaluation.

It never prints the API key.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

DEFAULT_URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_KEY_FILE = r"C:\Users\admin\.opencode-go.api_key"
PROBE_PROMPT = (
    "You are answering a bounded multiple-choice question. Reply with only the "
    "option number (no words, no explanation).\n\n"
    "QUESTION: Which action should the assistant take?\n"
    "OPTIONS:\n"
    "1. call a tool\n"
    "2. ask the user for more information\n"
    "3. answer directly\n"
    "4. cannot answer\n"
    "Reply with only the option number."
)


def one_call(
    session: requests.Session,
    *,
    url: str,
    model: str,
    extra: dict,
    index: int,
    timeout: float,
) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROBE_PROMPT}],
        "max_tokens": 48,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
        **extra,
    }
    started = time.monotonic()
    response = session.post(url, json=body, timeout=timeout)
    elapsed = time.monotonic() - started
    print(f"\n=== call {index} extra={json.dumps(extra, ensure_ascii=False)} ===")
    print("http_status", response.status_code, "elapsed_s", round(elapsed, 3))
    interesting_headers = {
        k: v
        for k, v in response.headers.items()
        if k.lower().startswith("x-opencode")
        or k.lower() in {"date", "server", "content-type", "retry-after"}
    }
    print("headers", json.dumps(interesting_headers, ensure_ascii=False))
    try:
        payload = response.json()
    except Exception:
        print("body_text", response.text[:1500])
        return
    print("top_level_keys", sorted(payload.keys()))
    if response.status_code != 200:
        print("error", json.dumps(payload, ensure_ascii=False)[:2000])
        return
    message = payload.get("choices", [{}])[0].get("message") or {}
    print("finish_reason", payload.get("choices", [{}])[0].get("finish_reason"))
    print("message", json.dumps(message, ensure_ascii=False)[:2000])
    print("usage", json.dumps(payload.get("usage"), ensure_ascii=False))
    for key in ("opencode", "cost", "allowance"):
        if key in payload:
            print(key, json.dumps(payload[key], ensure_ascii=False)[:1500])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--key-file", type=Path, default=Path(DEFAULT_KEY_FILE))
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--session-id", default="")
    args = ap.parse_args()

    key = args.key_file.read_text(encoding="utf-8").strip()
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "llm-study-decision-eval/1.0",
        }
    )
    if args.session_id:
        session.headers["x-opencode-session"] = args.session_id
    print("url", args.url, "model", args.model, "key_chars", len(key))
    variants = [
        ("default", {}),
        ("thinking_disabled", {"thinking": {"type": "disabled"}}),
    ]
    for i, (name, extra) in enumerate(variants, 1):
        print(f"\n--- variant {name} ---")
        one_call(session, url=args.url, model=args.model, extra=extra, index=i, timeout=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
