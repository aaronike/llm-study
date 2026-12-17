import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path("/mnt/c/Users/admin/Documents/llm-study/bench/nemotron-decision")
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ENDPOINT = os.environ.get("DECISION_ENDPOINT", "http://127.0.0.1:8004/v1/systemone")
MODEL = os.environ.get("DECISION_MODEL", "nemotron-3.5-decision-8b")


def server_label(default: str) -> str:
    """Use a run-specific server description for adapters/other model stacks."""
    return os.environ.get("DECISION_SERVER_LABEL") or default

W2C_INSTRUCTION = (
    "Decide the best next action for the assistant, given the user's request and the "
    "available tools. Choose exactly one of the offered responses."
)

BANKING_INSTRUCTION = (
    "Identify the banking intent expressed in the customer's message. "
    "Choose the single intent that best matches the message."
)

CLINC_INSTRUCTION = (
    "Identify the intent of the user's assistant request. Choose the single intent "
    "that best matches it, or 'oos' when none of the supported intents fits."
)


def load_when2call():
    path = DATA / "when2call" / "when2call_test_mcq.jsonl"
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                row = json.loads(line)
                row["_index"] = i
                rows.append(row)
    return rows


def w2c_payload(row):
    tools = []
    for raw in row.get("tools") or []:
        try:
            tools.append(json.loads(raw) if isinstance(raw, str) else raw)
        except Exception:
            tools.append(raw)
    state = {
        "user_request": row["question"],
        "available_tools": tools,
    }
    answers = {str(k): str(v) for k, v in (row.get("answers") or {}).items()}
    questions = {
        "action": {
            "type": "choice",
            "instructions": W2C_INSTRUCTION,
            "criteria": answers,
        }
    }
    meta = {
        "index": row.get("_index"),
        "uuid": row.get("uuid"),
        "source": row.get("source"),
        "source_id": row.get("source_id"),
        "target": row.get("correct_answer"),
    }
    return state, questions, meta


def load_banking77():
    import pyarrow.parquet as pq

    path = DATA / "banking77" / "test.parquet"
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"huggingface"].decode("utf-8"))
    names = meta["info"]["features"]["label"]["names"]
    df = table.select(["text", "label"]).to_pandas()
    items = []
    for i, row in enumerate(df.itertuples(index=False)):
        items.append(
            {
                "index": i,
                "text": row.text,
                "label": int(row.label),
                "label_name": names[int(row.label)],
                "label_names": names,
            }
        )
    return items


def load_clinc150():
    import pyarrow.parquet as pq

    path = DATA / "clinc150" / "test_plus.parquet"
    table = pq.read_table(path)
    meta = json.loads(table.schema.metadata[b"huggingface"].decode("utf-8"))
    names = meta["info"]["features"]["intent"]["names"]
    df = table.select(["text", "intent"]).to_pandas()
    items = []
    for i, row in enumerate(df.itertuples(index=False)):
        items.append(
            {
                "index": i,
                "text": row.text,
                "label": int(row.intent),
                "label_name": names[int(row.intent)],
                "label_names": names,
            }
        )
    return items


def _humanize(name):
    return "out of scope (none of the supported intents matches)" if name == "oos" else name.replace("_", " ")


def classification_payload(text, label_names, instruction, descriptions=True):
    if descriptions:
        criteria = {name: _humanize(name) for name in label_names}
    else:
        criteria = {name: None for name in label_names}
    questions = {
        "intent": {
            "type": "choice",
            "instructions": instruction,
            "criteria": criteria,
        }
    }
    state = {"user_message": text}
    return state, questions


def load_evalsafe():
    q = pd.read_parquet(DATA / "evalsafe" / "questions.parquet")
    return q


def evalsafe_payload(row):
    q = json.loads(row["question_json"]) if isinstance(row["question_json"], str) else row["question_json"]
    state = json.loads(row["state_json"]) if isinstance(row["state_json"], str) else row["state_json"]
    kind = row["kind"]
    instructions = q.get("instruction", "")
    if kind == "noul":
        levels = q.get("levels") or []
        desc = {}
        for level in levels:
            label = str(level.get("label", level.get("value", ""))).lower()
            desc[label] = level.get("description", "")
        ptrue = desc.get("true", next((v for k, v in desc.items() if k in ("1", "yes")), ""))
        pfalse = desc.get("false", next((v for k, v in desc.items() if k in ("0", "no")), ""))
        question = {
            "type": "noul",
            "instructions": instructions,
            "criteria": {"true": ptrue, "false": pfalse},
        }
    elif kind == "choice":
        criteria = {}
        for choice in q.get("choices") or []:
            criteria[str(choice["name"])] = str(choice.get("description", ""))
        question = {"type": "choice", "instructions": instructions, "criteria": criteria}
    elif kind == "score":
        levels = sorted(q.get("levels") or [], key=lambda x: x.get("value", 0))
        question = {
            "type": "score",
            "instructions": instructions,
            "criteria": [str(level.get("description", "")) for level in levels],
        }
    else:
        raise ValueError(f"unknown EvalSafe kind: {kind}")
    return state, {row["question_instance_id"]: question}


def _prob_map(consensus):
    probs = consensus.get("probabilities")
    if isinstance(probs, np.ndarray):
        probs = probs.tolist()
    out = {}
    if isinstance(probs, list):
        for entry in probs:
            if isinstance(entry, dict):
                out[str(entry.get("option"))] = float(entry.get("probability", 0.0))
    return out


def evalsafe_target(row):
    q = json.loads(row["question_json"]) if isinstance(row["question_json"], str) else row["question_json"]
    consensus = row["consensus"]
    pm = _prob_map(consensus)
    kind = row["kind"]
    if kind == "noul":
        p_true = None
        for key, value in pm.items():
            if key.lower() in ("true", "yes", "1"):
                p_true = value
        if p_true is None:
            p_true = float(consensus.get("answer_json") == "true")
        return {
            "kind": kind,
            "p_true": p_true,
            "p_false": 1.0 - p_true,
            "raw_probabilities": pm,
        }
    if kind == "choice":
        return {"kind": kind, "probabilities": pm, "raw_probabilities": pm}
    if kind == "score":
        levels = sorted(q.get("levels") or [], key=lambda x: x.get("value", 0))
        values = [float(level.get("value", i)) for i, level in enumerate(levels)]
        expected = consensus.get("expected_score")
        if expected is None:
            expected = sum(v * pm.get(str(level.get("value")), 0.0) for v, level in zip(values, levels))
        return {
            "kind": kind,
            "expected_score": float(expected),
            "range": float(max(values) - min(values)),
            "level_values": values,
            "raw_probabilities": pm,
        }
    raise ValueError(f"unknown EvalSafe kind: {kind}")


def jsd_base2(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum() if p.sum() else np.ones_like(p) / len(p)
    q = q / q.sum() if q.sum() else np.ones_like(q) / len(q)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def macro_f1(y_true, y_pred, labels):
    labels = list(labels)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for label in labels:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def layout_read_kwargs(layout):
    if layout == "accuracy":
        return None
    if layout == "throughput":
        return {"decision_attention_layout": "state_sees_no_questions"}
    raise ValueError(f"unknown layout: {layout}")


def post_systemone(client, state, questions, *, read_kwargs=None, retries=4, timeout=900.0):
    payload = {"model": MODEL, "state": state, "questions": questions}
    if read_kwargs:
        payload["read_kwargs"] = read_kwargs
    started = time.perf_counter()
    last = None
    for attempt in range(retries):
        try:
            r = client.post(ENDPOINT, json=payload, timeout=timeout)
        except httpx.HTTPError as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 8.0))
            continue
        elapsed = (time.perf_counter() - started) * 1000.0
        if r.status_code == 200:
            try:
                data = r.json()
            except Exception as e:
                return {
                    "ok": False,
                    "status": r.status_code,
                    "error": f"bad json: {e}",
                    "latency_ms": elapsed,
                }
            return {"ok": True, "status": 200, "response": data, "latency_ms": elapsed}
        text = r.text[:2000]
        last = f"HTTP {r.status_code}: {text}"
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(2 ** attempt, 8.0))
            continue
        return {
            "ok": False,
            "status": r.status_code,
            "error": text,
            "latency_ms": elapsed,
        }
    return {
        "ok": False,
        "status": None,
        "error": last or "request failed",
        "latency_ms": (time.perf_counter() - started) * 1000.0,
    }


def run_many(jobs, worker, concurrency, progress_label="items", every=50):
    """jobs: list of (index, payload_data); worker(item, client) -> result dict.

    Returns a list of results in input order. Saves nothing by itself.
    """
    results = [None] * len(jobs)
    lock = threading.Lock()
    done = 0
    started = time.perf_counter()
    limits = httpx.Limits(max_connections=max(8, concurrency * 2), max_keepalive_connections=max(8, concurrency * 2))
    timeout = httpx.Timeout(900.0, connect=15.0)
    with httpx.Client(limits=limits, timeout=timeout) as client:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {
                pool.submit(worker, item, client): idx
                for idx, item in jobs
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    results[idx] = fut.result()
                except Exception as e:
                    results[idx] = {"ok": False, "error": f"worker exception: {type(e).__name__}: {e}"}
                with lock:
                    done += 1
                    if done % every == 0 or done == len(jobs):
                        elapsed = time.perf_counter() - started
                        rate = done / elapsed if elapsed else 0.0
                        print(
                            f"[{progress_label}] {done}/{len(jobs)} "
                            f"elapsed={elapsed:.1f}s rate={rate:.2f}/s",
                            flush=True,
                        )
    return results


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
