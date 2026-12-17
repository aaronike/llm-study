#!/usr/bin/env python3
"""Summarize prompt/completion token usage from the Qwen adapter call log.

Usage:
    python summarize_token_usage.py [--call-log PATH] [--write PATH]

The five task windows are the START/END timestamps in the eval logs (Asia/Shanghai).
Only calls inside those windows are counted in the official totals.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOG = ROOT / "bench" / "qwen4-strata" / "logs" / "qwen-adapter-calls.jsonl"
EVAL_LOG_DIR = ROOT / "bench" / "qwen4-strata" / "results" / "eval-logs"
CST = timezone(timedelta(hours=8))


def parse_local_ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CST)


def windows_from_logs() -> list[tuple[str, datetime, datetime]]:
    out = []
    for name in ("when2call", "banking77", "clinc150", "evalsafe", "jevbench"):
        text = (EVAL_LOG_DIR / f"{name}.log").read_text(encoding="utf-8")
        start = end = None
        for line in text.splitlines():
            if line.startswith("["):
                stamp = line[1:20]
                if " START " in line[:35]:
                    start = parse_local_ts(stamp)
                if " END " in line[:35] and " rc=" in line[:60]:
                    end = parse_local_ts(stamp)
        if not start or not end:
            raise SystemExit(f"missing START/END in {name}.log")
        out.append((name, start.astimezone(timezone.utc), end.astimezone(timezone.utc)))
    return out


def empty_stats() -> dict:
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "ok": 0,
        "failed": 0,
        "types": Counter(),
        "attempts": Counter(),
        "max_prompt_tokens": 0,
    }


def add(stats: dict, row: dict) -> None:
    usage = row.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    stats["calls"] += 1
    stats["prompt_tokens"] += prompt
    stats["completion_tokens"] += completion
    stats["total_tokens"] += total
    stats["reasoning_tokens"] += int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    )
    stats["cached_tokens"] += int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    stats["ok"] += 1 if row.get("ok") else 0
    stats["failed"] += 0 if row.get("ok") else 1
    stats["types"][str(row.get("type"))] += 1
    stats["attempts"][str(row.get("attempt"))] += 1
    stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], prompt)


def as_json(stats: dict) -> dict:
    out = dict(stats)
    out["types"] = dict(out["types"])
    out["attempts"] = dict(out["attempts"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--call-log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()

    # The runner's START/END lines have whole-second resolution. In this run the
    # last calls of when2call and banking77 fell on the END second; their own
    # windows end one second later so those calls are not attributed to the next
    # task. The next task then effectively starts one second into its log second.
    # EvalSafe/JevBench boundaries did not need this adjustment (no call on the
    # exact END second).
    raw_windows = windows_from_logs()
    shift = {
        "when2call": (timedelta(0), timedelta(seconds=1)),
        "banking77": (timedelta(seconds=1), timedelta(seconds=1)),
        "clinc150": (timedelta(seconds=1), timedelta(0)),
        "evalsafe": (timedelta(0), timedelta(0)),
        "jevbench": (timedelta(0), timedelta(0)),
    }
    windows = [
        (name, start + shift[name][0], end + shift[name][1])
        for name, start, end in raw_windows
    ]
    by_task = {name: empty_stats() for name, _, _ in windows}
    excluded = empty_stats()

    for line in args.call_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ts = datetime.fromisoformat(row["ts"]).astimezone(timezone.utc)
        matched = False
        for name, start, end in windows:
            if start <= ts < end:
                add(by_task[name], row)
                matched = True
                break
        if not matched:
            add(excluded, row)

    total = empty_stats()
    for stats in by_task.values():
        for key in ("calls", "prompt_tokens", "completion_tokens", "total_tokens",
                    "reasoning_tokens", "cached_tokens", "ok", "failed"):
            total[key] += stats[key]
        total["max_prompt_tokens"] = max(total["max_prompt_tokens"], stats["max_prompt_tokens"])
        total["types"].update(stats["types"])
        total["attempts"].update(stats["attempts"])

    result = {
        "source": str(args.call_log),
        "windows_utc": [(name, start.isoformat(), end.isoformat()) for name, start, end in windows],
        "by_task": {name: as_json(stats) for name, stats in by_task.items()},
        "full_run_total": as_json(total),
        "excluded_outside_windows": as_json(excluded),
        "note": "Token counts come from the Strata chat-completions usage returned by the Qwen "
                "adapter log. Only calls inside the START/END windows of the full eval run are "
                "counted; pilots and other adapter calls are excluded. Windows are adjusted by "
                "one second at when2call/banking77/clinc150 boundaries because runner timestamps "
                "are truncated to whole seconds. Calls with attempt=1 are format-retry calls and "
                "are included in the token totals.",
    }
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
