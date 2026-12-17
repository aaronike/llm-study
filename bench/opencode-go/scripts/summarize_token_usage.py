#!/usr/bin/env python3
"""Summarize full-run token usage from the DeepSeek/OpenCode Go adapter log.

Attribution is question-group based, not timestamp-window based: the runner
executes the five tasks sequentially, so every logged (request_id, question_id)
group completes before the next task starts. The first 3,652 groups belong to
When2Call, the next 3,080 to BANKING77, the next 5,500 to CLINC150, the next
7,500 to EvalSafe; the remainder is JevBench.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOG = ROOT / "bench" / "opencode-go" / "logs" / "deepseek-adapter-calls.jsonl"
EVAL_LOG_DIR = ROOT / "bench" / "opencode-go" / "results" / "eval-logs"
CST = timezone(timedelta(hours=8))
TASK_COUNTS = [
    ("when2call", 3652),
    ("banking77", 3080),
    ("clinc150", 5500),
    ("evalsafe", 7500),
    ("jevbench", None),
]


def parse_local_ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CST)


def windows_from_logs(
    eval_log_dir: Path,
) -> tuple[datetime, datetime, list[tuple[str, str, str]]]:
    starts = []
    ends = []
    spans = []
    for name in ("when2call", "banking77", "clinc150", "evalsafe", "jevbench"):
        text = (eval_log_dir / f"{name}.log").read_text(encoding="utf-8")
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
        starts.append(start)
        ends.append(end)
        spans.append((name, start.isoformat(), end.isoformat()))
    return min(starts).astimezone(timezone.utc), max(ends).astimezone(timezone.utc), spans


def empty_stats() -> dict:
    return {
        "calls": 0,
        "groups": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cache_read_tokens": 0,
        "reasoning_tokens": 0,
        "allowance": 0.0,
        "list_cost": 0.0,
        "ok": 0,
        "failed": 0,
        "attempts": Counter(),
        "types": Counter(),
    }


def add_call(stats: dict, row: dict) -> None:
    usage = row.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    opencode = usage.get("opencode") or {}
    stats["calls"] += 1
    stats["prompt_tokens"] += prompt
    stats["completion_tokens"] += completion
    stats["total_tokens"] += total
    stats["cache_read_tokens"] += int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    stats["reasoning_tokens"] += int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    )
    try:
        stats["allowance"] += float(opencode.get("allowance") or 0.0)
        stats["list_cost"] += float(opencode.get("list_cost") or 0.0)
    except (TypeError, ValueError):
        pass
    stats["ok"] += 1 if row.get("ok") else 0
    stats["failed"] += 0 if row.get("ok") else 1
    stats["attempts"][str(row.get("attempt"))] += 1
    stats["types"][str(row.get("type"))] += 1


def as_json(stats: dict) -> dict:
    out = dict(stats)
    out["attempts"] = dict(out["attempts"])
    out["types"] = dict(out["types"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--call-log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--eval-log-dir", type=Path, default=EVAL_LOG_DIR)
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()

    start, end, spans = windows_from_logs(args.eval_log_dir)
    records = []
    excluded = []
    event_lines = 0
    for line in args.call_log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "usage" not in row:
            event_lines += 1
            continue
        ts = datetime.fromisoformat(row["ts"]).astimezone(timezone.utc)
        if start <= ts <= end:
            records.append(row)
        else:
            excluded.append(row)

    groups: OrderedDict[tuple[str, str], list[dict]] = OrderedDict()
    for row in records:
        key = (str(row.get("request_id")), str(row.get("question_id")))
        groups.setdefault(key, []).append(row)

    by_task = {name: empty_stats() for name, _ in TASK_COUNTS}
    group_items = list(groups.items())
    cursor = 0
    for name, count in TASK_COUNTS:
        task_groups = group_items[cursor:] if count is None else group_items[cursor : cursor + count]
        if count is not None:
            if len(task_groups) != count:
                raise SystemExit(
                    f"{name}: expected {count} question groups, got {len(task_groups)}"
                )
            cursor += count
        else:
            cursor = len(group_items)
        stats = by_task[name]
        for _, calls in task_groups:
            stats["groups"] += 1
            for call in calls:
                add_call(stats, call)

    total = empty_stats()
    total["groups"] = len(group_items)
    for stats in by_task.values():
        for key in (
            "calls",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cache_read_tokens",
            "reasoning_tokens",
            "allowance",
            "list_cost",
            "ok",
            "failed",
        ):
            total[key] += stats[key]
        total["attempts"].update(stats["attempts"])
        total["types"].update(stats["types"])

    result = {
        "source": str(args.call_log),
        "full_run_start_utc": start.isoformat(),
        "full_run_end_utc": end.isoformat(),
        "task_spans": [{"task": n, "start": s, "end": e} for n, s, e in spans],
        "by_task": {name: as_json(stats) for name, stats in by_task.items()},
        "full_run_total": as_json(total),
        "excluded_calls_outside_run": len(excluded),
        "event_lines_skipped": event_lines,
        "note": "Token counts come from OpenCode Go response usage. Attribution is by "
                "question group in log order (tasks run sequentially); retry attempts "
                "are counted inside their question groups. allowance "
                "and list_cost are the Go response's opencode accounting fields in USD.",
    }
    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
