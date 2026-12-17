#!/usr/bin/env python3
"""Request-level benchmark client for the local Strata Qwen4 server.

The client builds prompts of requested token sizes, sends one non-streaming
chat completion at a time, and records both the server's response timings and
the matching engine log lines (draft acceptance, expert-cache and KV stats).
It can be imported by run_suite.py or run directly for a single case list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "pylib"))
try:
    from tokenizers import Tokenizer  # type: ignore
except Exception:  # pragma: no cover - a fallback is provided
    Tokenizer = None

TOKENIZER_PATH = ROOT / "models" / "qwen4_tokenizer" / "tokenizer.json"
TEMPLATE_OVERHEAD = 23
SHORT_QUESTION = (
    "In one paragraph, explain how caching hot experts helps a mixture-of-experts "
    "model run on a 16 GB graphics card."
)
INSTRUCTION = (
    "\n\nWrite a detailed technical summary of the text above in English (about 300 "
    "words). Focus on the main arguments. Do not ask questions."
)

# A few thousand tokens of ordinary technical prose. The benchmark repeats this
# material to fill long contexts; the case nonce makes every request's prefix unique.
FILLER = """
Local language-model inference is limited by memory capacity and memory bandwidth.
A dense model must read all of its weights for every generated token. A sparse
mixture-of-experts model instead routes each token to a small subset of its expert
blocks, while the attention and shared layers still run on every token. This changes
the shape of the problem: total model size determines whether the weights fit in
video memory, but the number and popularity of the routed experts determine how often
the fast tiers are used. Engineers therefore measure two different things, the
working set that the router actually touches in a workload and the total storage that
the checkpoint occupies on disk.

Modern accelerator memory is arranged in levels. Registers and shared memory serve
the arithmetic units directly. Device memory offers hundreds of gigabytes per second
but a capacity of only a few gigabytes per consumer card. System memory is much larger
and much slower, and an NVMe drive is larger again at a fraction of the bandwidth.
When a model does not fit entirely in device memory, the runtime must decide which
weights stay in each level. A static scheme chooses whole layers for each tier before
the workload begins. A routing-aware scheme observes which experts are requested and
keeps the active ones in the fastest tier, admitting and evicting entries as the
distribution of requests changes. Both approaches are correct, but their performance
depends very differently on the context length and on the mix of prompts.

Context length matters because attention needs a key and a value for every stored
token. In a conventional transformer all layers cache this state, so doubling the
context doubles the cache. Hybrid architectures reduce that cost. Linear-attention or
gated-delta layers keep a fixed-size recurrent state independent of sequence length,
and sparse-attention layers keep a cache only in selected blocks. Even when only ten
of forty layers require full attention, long prompts consume both memory and compute:
the prompt pass must process every token, and the decode pass must read the cache that
the verifier needs. Techniques such as quantizing the cache to eight bits, pinning a
fixed number of recent cells in device memory, and streaming older cells from host
memory let a small card serve a much longer window, at the cost of more bookkeeping
and more data movement.

Speculative decoding attacks a different bottleneck. Instead of sending one token
through a large model at a time, a small draft head proposes several candidate tokens,
and the target model verifies them in a single pass. Accepted drafts produce multiple
outputs per target evaluation. The speedup depends on acceptance: if the draft is
usually wrong, the extra work is wasted; if it is usually right, the machine does less
memory traffic per emitted token. The draft head may share the target architecture but
have far fewer parameters, or it may be trained specifically for the task. A stable
measurement reports both the decode rate and the fraction of proposed tokens that were
accepted. It also keeps sampling conditions fixed, because a greedy decode and a
sampled decode can lead to very different acceptance rates even on the same prompt.

Quantization trades precision for size and bandwidth. Weight formats with three or
four bits per parameter reduce the bytes read per token, which often matters more than
peak floating-point throughput for single-stream generation. Low-bit formats are not
equivalent: some use non-linear codebooks, some preserve particular projections at
higher precision, and some require custom kernels. Users should distinguish between
the nominal bit width and the size of the actual file, which includes embeddings,
output heads, expert tables, multimodal towers, and draft heads. For a model with a
large n-gram embedding table, that auxiliary data can be a quarter of the checkpoint
even though it contributes only a small part of the arithmetic of an average token.
Long-context work also depends on how the cache is represented, since caching three-bit
weights while keeping a sixteen-bit key-value store can shift the bottleneck.

Benchmarking a memory-constrained runtime requires clear controls. Record the exact
model files, the tokenizer, the driver and engine versions, the context-window
setting, the number of slots, and the sampling arguments. Report the actual number of
prompt tokens and generated tokens instead of only a nominal context size. Distinguish
prompt processing, which is parallel and compute-bound, from token generation, which is
sequential and bandwidth-bound. Warm the server before measuring so one-time allocation
and graph capture do not dominate the first request. State whether caches were warm or
cold and whether the reported throughput includes the first token. If the comparison
changes a quantization, a speculation setting, or a context window at the same time as
the engine, say so; otherwise readers cannot attribute the difference to the intended
variable.

For a local setup, practical decisions follow from these measurements. A shorter
context window and a higher-precision cache often make more experts resident and reduce
swapping. A larger host-memory budget can keep the dense weights and expert tables away
from the SSD, which helps long contexts but does not eliminate the cost of attention.
A bigger GPU raises both capacity and bandwidth and can move the bottleneck from data
movement back to arithmetic. The best configuration depends on workload shape: short
chat turns benefit from aggressive speculation, while long document questions benefit
from a stable prompt path, enough memory for the cache, and a CPU pool that does not
starve the device. Measurements should therefore include several prompt lengths and
several repetitions rather than a single peak number.
"""


def load_tokenizer(path: Path = TOKENIZER_PATH):
    if Tokenizer is None:
        return None
    tokenizer = Tokenizer.from_file(str(path))
    if hasattr(tokenizer, "compile"):
        return tokenizer.compile()
    return tokenizer


def encode(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False).ids


def build_user_content(tok, case: dict[str, Any], run_id: str) -> tuple[str, dict[str, Any]]:
    label = str(case["label"])
    nonce = f"[run {run_id} | case {label} | unique {secrets.token_hex(4)}] "
    if case.get("short"):
        text = nonce + str(case.get("short_text") or SHORT_QUESTION)
        tokens = len(encode(tok, text)) if tok else None
        return text, {"target_tokens": None, "content_tokens": tokens, "short": True}

    target_total = int(case["target_tokens"])
    budget = max(32, target_total - TEMPLATE_OVERHEAD)
    intro = nonce + "\n\n"
    instruction = INSTRUCTION
    if tok is None:
        filler = (FILLER * ((budget * 4) // max(1, len(FILLER)) + 1))[: max(64, budget * 4)]
        text = intro + filler + instruction
        return text, {
            "target_tokens": target_total,
            "content_tokens": None,
            "short": False,
            "approx_chars": len(text),
        }

    intro_ids = encode(tok, intro)
    instruction_ids = encode(tok, instruction)
    filler_ids = encode(tok, FILLER)
    fill_budget = max(32, budget - len(intro_ids) - len(instruction_ids))
    repeats = fill_budget // max(1, len(filler_ids)) + 1
    body_ids = (filler_ids * repeats)[:fill_budget]
    ids = intro_ids + body_ids + instruction_ids
    text = tok.decode(ids)
    return text, {
        "target_tokens": target_total,
        "content_tokens": len(encode(tok, text)),
        "short": False,
        "filler_tokens": len(filler_ids),
    }


def parse_new_log(text: str, prompt_tokens: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    prompt = None
    for match in re.finditer(
        r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in "
        r"([\d.]+) ms \(([\d.]+) tok/s\), (\d+) generated in ([\d.]+) ms "
        r"\(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+), (\d+) checkpoints",
        text,
    ):
        prompt = {
            "prompt_tokens": int(match.group(1)),
            "reused_tokens": int(match.group(2)),
            "read_tokens": int(match.group(3)),
            "prompt_ms": float(match.group(4)),
            "prompt_tok_s": float(match.group(5)),
            "generated_tokens": int(match.group(6)),
            "decode_ms": float(match.group(7)),
            "decode_tok_s": float(match.group(8)),
            "draft_accepted": int(match.group(9)),
            "draft_total": int(match.group(10)),
            "checkpoints": int(match.group(11)),
        }
    if prompt is not None and (prompt_tokens is None or prompt["prompt_tokens"] == prompt_tokens):
        out.update(prompt)
    elif prompt is not None:
        out.update(prompt)

    cache = list(
        re.finditer(
            r"strata serve: decode expert cache hit rate: ([\d.]+)% "
            r"\((\d+) hits / (\d+) lookups\); (\d+) more read by the GPU over PCIe "
            r"or from another GPU \(([\d.]+)% of all (\d+) routed\)",
            text,
        )
    )
    if cache:
        match = cache[-1]
        out["expert_cache"] = {
            "hit_rate_pct": float(match.group(1)),
            "hits": int(match.group(2)),
            "lookups": int(match.group(3)),
            "over_pcie": int(match.group(4)),
            "over_pcie_pct": float(match.group(5)),
            "routed": int(match.group(6)),
        }

    kv = list(
        re.finditer(
            r"strata serve: KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, "
            r"([\d.]+) MiB read from RAM",
            text,
        )
    )
    if kv:
        match = kv[-1]
        out["kv_streaming"] = {
            "vram_hit_pct": float(match.group(1)),
            "block_reads": int(match.group(2)),
            "ram_mib": float(match.group(3)),
        }
    return out


def read_log_delta(path: Path, offset: int) -> tuple[str, int]:
    try:
        size = path.stat().st_size
        if offset > size:
            offset = 0
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
        return data.decode("utf-8", errors="replace"), size
    except OSError:
        return "", offset


def send_case(
    *,
    base_url: str,
    model: str,
    text: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: float,
    engine_log: Path | None,
    case_meta: dict[str, Any],
    label: str,
    warmup: bool = False,
) -> dict[str, Any]:
    offset = 0
    if engine_log:
        try:
            offset = engine_log.stat().st_size
        except OSError:
            offset = 0
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "stream": False,
    }
    record: dict[str, Any] = {
        "label": label,
        "warmup": warmup,
        "request": {
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "content_chars": len(text),
            "content_sha256": hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest(),
            **case_meta,
        },
    }
    started = time.time()
    try:
        response = requests.post(
            base_url.rstrip("/") + "/v1/chat/completions",
            json=payload,
            timeout=(20, timeout),
        )
        elapsed = time.time() - started
        record["http_status"] = response.status_code
        record["client_elapsed_s"] = round(elapsed, 3)
        if response.status_code != 200:
            record["error_body"] = response.text[:4000]
            return record
        data = response.json()
    except Exception as exc:  # noqa: BLE001 - the suite records the exact failure
        record["client_elapsed_s"] = round(time.time() - started, 3)
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record

    record["response_id"] = data.get("id")
    record["model"] = data.get("model")
    record["usage"] = data.get("usage")
    record["timings"] = data.get("timings")
    choices = data.get("choices") or []
    if choices:
        choice = choices[0]
        record["finish_reason"] = choice.get("finish_reason")
        message = choice.get("message") or {}
        content = message.get("content")
        record["content_preview"] = (content or "")[:1200]
        record["content_chars"] = len(content or "")
        record["reasoning_preview"] = (message.get("reasoning_content") or "")[:300]

    time.sleep(0.4)
    if engine_log:
        log_text, offset = read_log_delta(engine_log, offset)
        prompt_tokens = None
        if isinstance(record.get("timings"), dict):
            prompt_tokens = record["timings"].get("prompt_n")
        if isinstance(record.get("usage"), dict):
            prompt_tokens = record["usage"].get("prompt_tokens", prompt_tokens)
        parsed = parse_new_log(log_text, prompt_tokens)
        record["engine"] = parsed
        record["engine_log_excerpt"] = log_text[-6000:]
    return record


def run_cases(
    *,
    base_url: str,
    model: str,
    cases: list[dict[str, Any]],
    tokenizer,
    engine_log: Path | None,
    run_id: str,
    timeout: float,
    temperature: float,
    top_p: float,
    on_result=None,
) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        text, meta = build_user_content(tokenizer, case, run_id)
        max_tokens = int(case.get("max_tokens", 256))
        label = str(case["label"])
        print(
            f"REQUEST {label}: target={started_target(case)} "
            f"content_tokens={meta.get('content_tokens')} max_new={max_tokens}",
            flush=True,
        )
        result = send_case(
            base_url=base_url,
            model=model,
            text=text,
            max_tokens=max_tokens,
            temperature=float(case.get("temperature", temperature)),
            top_p=float(case.get("top_p", top_p)),
            timeout=timeout,
            engine_log=engine_log,
            case_meta=meta,
            label=label,
        )
        results.append(result)
        if on_result is not None:
            on_result(result)
        if result.get("timings"):
            timings = result["timings"]
            def number(key: str) -> str:
                value = timings.get(key)
                return f"{value:.1f}" if isinstance(value, (int, float)) else "?"

            print(
                f"  prompt_n={timings.get('prompt_n')} predicted_n={timings.get('predicted_n')} "
                f"prefill={number('prompt_per_second')} tok/s "
                f"decode={number('predicted_per_second')} tok/s "
                f"drafts={timings.get('draft_n_accepted')}/{timings.get('draft_n')} "
                f"elapsed={result.get('client_elapsed_s')}s",
                flush=True,
            )
        else:
            print(f"  FAILED: {result.get('error') or result.get('error_body')}", flush=True)
    return results


def started_target(case: dict[str, Any]) -> Any:
    return "short" if case.get("short") else case.get("target_tokens")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", default="qwen4-35b-a3b-iq3-m-uncensored")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--engine-log")
    parser.add_argument("--tokenizer", default=str(TOKENIZER_PATH))
    parser.add_argument("--run-id", default=time.strftime("run-%Y%m%d-%H%M%S"))
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8-sig"))
    tokenizer = load_tokenizer(Path(args.tokenizer)) if Path(args.tokenizer).is_file() else None
    results = run_cases(
        base_url=args.base_url,
        model=args.model,
        cases=cases,
        tokenizer=tokenizer,
        engine_log=Path(args.engine_log) if args.engine_log else None,
        run_id=args.run_id,
        timeout=args.timeout,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    output = {
        "schema_version": 1,
        "run_id": args.run_id,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": args.base_url,
        "model": args.model,
        "cases": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failed = [r for r in results if "error" in r or "error_body" in r]
    if failed:
        print(f"{len(failed)} case(s) failed; details in {out}", flush=True)
        return 1
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
