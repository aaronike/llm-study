#!/usr/bin/env python3
"""Estimate Qwen/SystemOne-adapter prompt volume for the decision tasks.

This is a planning helper, not part of the scored evaluation. Prompt chars are
rendered with the same option/question renderer as the Qwen adapter; token
counts are approximate (the measured chars/token ratio is used as a guide).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/c/Users/admin/Documents/llm-study")
sys.path.insert(0, str(REPO / "bench" / "nemotron-decision" / "eval"))
sys.path.insert(0, str(REPO / "bench" / "qwen4-strata" / "scripts"))

from common import (  # noqa: E402
    BANKING_INSTRUCTION,
    CLINC_INSTRUCTION,
    classification_payload,
    evalsafe_payload,
    load_banking77,
    load_clinc150,
    load_evalsafe,
    load_when2call,
    w2c_payload,
)
from qwen_systemone_adapter import _option_plan, _render_messages  # noqa: E402

CHARS_PER_TOKEN = 3.3947


def message_chars(state, questions):
    total = 0
    for question in questions.values():
        plan = _option_plan(question)
        total += sum(len(m["content"]) for m in _render_messages(state, question, plan))
    return total


def report(name, values):
    a = np.asarray(values, dtype=float)
    total_tokens = float(a.sum() / CHARS_PER_TOKEN)
    info = {
        "n": int(a.size),
        "total_chars": int(a.sum()),
        "est_total_prompt_tokens": round(total_tokens),
        "chars_mean": round(float(a.mean()), 1),
        "chars_p50": round(float(np.median(a)), 1),
        "chars_p95": round(float(np.percentile(a, 95)), 1),
        "chars_max": int(a.max()),
        "est_low_throughput_hours": round(total_tokens / 1792.0 / 3600.0, 2),
        "est_high_throughput_hours": round(total_tokens / 4000.0 / 3600.0, 2),
    }
    print(name, json.dumps(info, ensure_ascii=False), flush=True)
    return info


def main():
    summary = {}
    summary["evalsafe"] = report(
        "evalsafe",
        [message_chars(*evalsafe_payload(row)) for row in load_evalsafe().to_dict(orient="records")],
    )
    summary["when2call"] = report(
        "when2call",
        [message_chars(state, questions) for state, questions, _ in (w2c_payload(row) for row in load_when2call())],
    )
    for name, loader, instruction in (
        ("banking77", load_banking77, BANKING_INSTRUCTION),
        ("clinc150", load_clinc150, CLINC_INSTRUCTION),
    ):
        items = loader()
        names = items[0]["label_names"]
        summary[name] = report(
            name,
            [message_chars(*classification_payload(it["text"], names, instruction, descriptions=False)) for it in items],
        )
    out = REPO / "bench" / "qwen4-strata" / "results" / "qwen-eval-volume-estimate.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
