#!/usr/bin/env python3
"""Gateway on :8000  (multi-model)

  GET  /study               -> overview page (LLM inference basics, no live metrics)
  GET  /study/deploy        -> deployment page (pick a model, start/stop it, see its metrics)
  GET  /study/strata        -> Strata / llama.cpp Qwen4 reproduction page (static charts)
  GET  /study/api/metrics   -> current snapshot + history for sparklines
                               ?model=<registry name> scopes it to that instance
  GET  /study/api/models    -> every model in model_registry.json (health + config summary)
  GET  /study/api/deploy    -> registry + health + launch params + current deploy job + GPU
  POST /study/api/deploy    -> {"model": "...", "action": "start"|"stop"}  (runs scripts/*.sh)
  GET  /study/api/model     -> legacy: default / first healthy model (old payload shape)
  POST /study/api/bench     -> start a benchmark job, returns {id}
  GET  /study/api/bench     -> ?id=... job status/progress/result
  /v1/*                     -> routed by the JSON body's "model" field:
                               known name  -> that model's port
                               unknown/absent -> first healthy upstream
  GET /v1/models            -> aggregated model list of all healthy upstreams
  GET /data/<file>.json     -> read-only docs/data/<file>.json snapshot
                               (whitelisted *.json, no path traversal; the
                               /study/data/<file>.json alias covers pages served
                               at nested routes, where relative data/... resolves there)
  GET /assets/runtime.js    -> docs/assets/runtime.js (also /study/assets/runtime.js)
  *    everything else      -> transparently proxied to the default upstream

Routing rule (explicit): a request whose "model" is NOT in the registry is
forwarded to the first HEALTHY upstream (the body is passed through unchanged,
so the upstream may still answer 404 for the unknown id).  When the registry
has no models at all the gateway falls back to the legacy :8001 upstream.
Every proxied response carries X-Gateway-{Route,Model,Port} headers and the
decision is logged to stdout.

Everything is stdlib only.
"""
import http.client
import json
import os
import re
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

UP_HOST = "127.0.0.1"
UP_PORT = 8001              # legacy fallback upstream (used when the registry is empty)
PORT = 8000
SERVER_DIR = Path(__file__).resolve().parent
BASE = SERVER_DIR.parent          # repo root
DOCS = BASE / "docs"
STUDY_FILE = DOCS / "study.html"
MODEL_FILE = DOCS / "model.html"
REGISTRY_FILE = SERVER_DIR / "model_registry.json"

PAGES = {
    "/study": "study.html",
    "/study/deploy": "deploy.html",
    "/study/model": "model.html",
    "/study/model-multi": "model.html",
    "/study/models": "models.html",
    "/study/systemone": "systemone.html",
    "/study/arch": "arch.html",
    "/study/tuning": "tuning.html",
    "/study/kvcache": "kvcache.html",
    "/study/quant": "quant.html",
    "/study/pd": "pd.html",
    "/study/strata": "strata.html",
    "/study/eval": "eval.html",
}

# 部署管理页用的启停脚本（与 scripts/start-model.sh、stop-model.sh 同一份实现）
SCRIPTS_DIR = BASE / "scripts"
DEPLOY_ACTIONS = {"start": "start-model.sh", "stop": "stop-model.sh"}
DEPLOY_LOG_MAX = 300

# 评测后端（独立进程）监听端口；/api/* 走它，其余仍走 vLLM
EVAL_PORT = 8010

HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}

LOCK = threading.Lock()
HISTORY = deque(maxlen=180)          # default/primary model的曲线点（兼容旧行为）
HISTORY_BY_MODEL = {}                # name -> deque，按模型分开的曲线点
SNAP_BY_MODEL = {}                   # name -> 最近一次快照
MODEL_DELTA = {}                     # name -> 逐模型速率/峰值状态
STATE = {
    "requests": 0,
    "chat_requests": 0,
    "errors": 0,
    "inflight": 0,
    "prev_gen_tokens": None,
    "prev_prompt_tokens": None,
    "prev_ts": None,
    "gen_tps": 0.0,
    "prompt_tps": 0.0,
    "req_tps": 0.0,
    "kv_peak": 0.0,
    "prev_requests": 0,
}
BENCH = {}
BENCH_ORDER = []


# --------------------------------------------------------------------------
# vLLM metrics
# --------------------------------------------------------------------------
def parse_metrics(text):
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        try:
            metric, value = line.rsplit(" ", 1)
            val = float(value)
        except ValueError:
            continue
        labels = ""
        if "{" in metric:
            name, rest = metric.split("{", 1)
            labels = rest.rstrip("}")
        else:
            name = metric
        out.setdefault(name, []).append((labels, val))
    return out


def msum(samples, name):
    return sum(v for _, v in samples.get(name, ()))


def le_of(labels):
    m = re.search(r'le="([^"]+)"', labels)
    if not m:
        return None
    raw = m.group(1)
    return float("inf") if raw in ("+Inf", "Inf") else float(raw)


def hist(samples, name):
    count = msum(samples, name + "_count")
    total = msum(samples, name + "_sum")
    if count <= 0:
        return None
    avg = total / count
    buckets = {}
    for labels, val in samples.get(name + "_bucket", ()):
        le = le_of(labels)
        if le is None:
            continue
        buckets[le] = buckets.get(le, 0.0) + val
    pairs = sorted(buckets.items())

    def quantile(p):
        target = count * p
        prev_le, prev_c = 0.0, 0.0
        for le, cum in pairs:
            if cum >= target:
                # 分位数落在第一个桶里时形状不可知（vLLM 的桶从 0.3s 起跳），
                # 桶内均匀假设会得到明显偏大的值，退回均值更诚实。
                if prev_c <= 0:
                    return avg
                if le == float("inf"):
                    return prev_le
                span = le - prev_le
                frac = (target - prev_c) / (cum - prev_c) if cum > prev_c else 0.0
                return prev_le + span * frac
            prev_le, prev_c = le, cum
        return pairs[-1][0] if pairs else avg

    return {
        "avg": avg,
        "p50": quantile(0.5),
        "p95": quantile(0.95),
        "p99": quantile(0.99),
        "count": int(count),
    }


def _port_for_model(model_name):
    """Resolve a model name to (port, entry). Unknown name -> default healthy upstream."""
    entries = upstream_entries()
    if model_name:
        wanted = str(model_name).strip().lower()
        for entry in entries:
            if entry["name"].lower() == wanted or (entry.get("label") or "").lower() == wanted:
                return entry["port"], entry
            if entry["name"].lower() in wanted:
                return entry["port"], entry
    entry = default_entry(entries)
    return (entry["port"] if entry else UP_PORT), entry


def fetch_metrics_text(timeout=10, port=None):
    port = port or default_port()
    try:
        conn = http.client.HTTPConnection(UP_HOST, port, timeout=timeout)
        conn.request("GET", "/metrics", headers={"Accept": "text/plain"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", "replace")
        conn.close()
        return body
    except Exception:  # noqa: BLE001
        return ""


def gpu_stats():
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6,
        ).stdout.strip().splitlines()[0]
        util, used, total, temp, power = [p.strip() for p in out.split(",")]
        return {
            "util": float(util), "mem_used": float(used), "mem_total": float(total),
            "temp": float(temp), "power": float(power),
        }
    except Exception:  # noqa: BLE001
        return None


def vllm_pid(port=None):
    """PID of the vLLM process serving `port` (falls back to the first vLLM found)."""
    port = port or default_port()
    try:
        pids = subprocess.run(["pgrep", "-f", "vllm serve"], capture_output=True,
                              text=True, timeout=4).stdout.split()
    except Exception:  # noqa: BLE001
        return None
    picked = None
    for raw_pid in pids:
        try:
            with open(f"/proc/{raw_pid}/cmdline", "rb") as fh:
                parts = fh.read().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        for idx, part in enumerate(parts):
            if part == "--port" and idx + 1 < len(parts):
                if _as_int(parts[idx + 1]) == port:
                    return _as_int(raw_pid)
            elif part.startswith("--port=") and _as_int(part.split("=", 1)[1]) == port:
                return _as_int(raw_pid)
        if picked is None:
            picked = _as_int(raw_pid)
    return picked


def vllm_rss_mb(pid):
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


# --------------------------------------------------------------------------
# Multi-model registry (model_registry.json, hot reloaded on mtime change)
# --------------------------------------------------------------------------
REGISTRY_CACHE = {"stamp": None, "models": [], "loaded_at": 0.0}
CONFIG_CACHE = {}


def _as_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _norm_registry_entry(raw):
    """Normalise one registry row; invalid rows are dropped, never fatal."""
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or raw.get("served_name") or "").strip()
    port = _as_int(raw.get("port"))
    if not name or not port:
        return None
    path = str(raw.get("path") or "").strip()
    launch = raw.get("launch") if isinstance(raw.get("launch"), dict) else {}
    return {
        "name": name,
        "port": port,
        "path": path,
        "label": str(raw.get("label") or name),
        "max_model_len": _as_int(raw.get("max_model_len")),
        "notes": raw.get("notes"),
        "launch": launch,
    }


def registry_models():
    """Current model registry. Re-reads the file whenever its mtime/size changes."""
    try:
        st = os.stat(REGISTRY_FILE)
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = None
    with LOCK:
        if stamp is not None and REGISTRY_CACHE["stamp"] == stamp:
            return [dict(m) for m in REGISTRY_CACHE["models"]]
        if stamp is None:
            return [dict(m) for m in REGISTRY_CACHE["models"]]

    models, seen_names, seen_ports = [], set(), set()
    try:
        raw = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[registry] cannot read {REGISTRY_FILE}: {exc!r}", flush=True)
        with LOCK:
            return [dict(m) for m in REGISTRY_CACHE["models"]]
    items = raw.get("models") if isinstance(raw, dict) else raw
    for item in items or []:
        entry = _norm_registry_entry(item)
        if not entry:
            print(f"[registry] skipped invalid row: {item!r}", flush=True)
            continue
        if entry["name"] in seen_names or entry["port"] in seen_ports:
            print(f"[registry] skipped duplicate name/port: {entry!r}", flush=True)
            continue
        seen_names.add(entry["name"])
        seen_ports.add(entry["port"])
        models.append(entry)

    with LOCK:
        previous = REGISTRY_CACHE["stamp"]
        REGISTRY_CACHE.update({"stamp": stamp, "models": models, "loaded_at": time.time()})
    if previous != stamp:
        summary = ", ".join(f"{m['name']}:{m['port']}" for m in models) or "(empty)"
        print(f"[registry] loaded {len(models)} model(s): {summary}", flush=True)
    return [dict(m) for m in models]


def upstream_entries():
    """Registry rows, or one synthetic legacy :8001 row when the registry is empty."""
    models = registry_models()
    if models:
        return models
    return [{"name": "legacy", "port": UP_PORT, "path": "", "label": "vLLM :8001",
             "max_model_len": None, "notes": None, "legacy": True}]


def registry_watcher(stop):
    """Log hot reloads; the actual reload happens lazily in registry_models()."""
    last = None
    while not stop.is_set():
        try:
            models = registry_models()
            names = tuple((m["name"], m["port"]) for m in models)
            if names != last:
                print(f"[registry] active models: {names or '(none)'}", flush=True)
                last = names
        except Exception as exc:  # noqa: BLE001
            print(f"[registry] watcher error: {exc!r}", flush=True)
        stop.wait(2)


# --------------------------------------------------------------------------
# Upstream health (parallel probes, 2 s cache, 1 s timeout)
# --------------------------------------------------------------------------
LIVE = {"ts": 0.0, "names": (), "data": {}}
LIVE_TTL = 2.0


def _http_json(port, path, timeout=1.0):
    """GET a JSON document from a local upstream; None on any failure."""
    conn = None
    try:
        conn = http.client.HTTPConnection(UP_HOST, port, timeout=timeout)
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status >= 400:
            return None
        return json.loads(body)
    except (OSError, ValueError):
        return None
    finally:
        if conn is not None:
            conn.close()


def live_models(entries=None):
    """Probe every entry's /v1/models in parallel. Cached for LIVE_TTL seconds."""
    entries = upstream_entries() if entries is None else entries
    names = tuple(e["name"] for e in entries)
    now = time.time()
    with LOCK:
        if LIVE["names"] == names and now - LIVE["ts"] < LIVE_TTL:
            return {k: dict(v) for k, v in LIVE["data"].items()}

    def probe(entry):
        payload = _http_json(entry["port"], "/v1/models", timeout=1.0)
        cards = []
        if isinstance(payload, dict):
            cards = [c for c in (payload.get("data") or []) if isinstance(c, dict)]
        first = cards[0] if cards else {}
        return entry["name"], {
            "ok": payload is not None,
            "models": cards,
            "served_name": first.get("id"),
            "max_model_len": _as_int(first.get("max_model_len")),
        }

    data = {}
    if entries:
        with ThreadPoolExecutor(max_workers=min(8, len(entries))) as pool:
            for name, info in pool.map(probe, entries):
                data[name] = info
    with LOCK:
        LIVE.update({"ts": now, "names": names, "data": data})
    return {k: dict(v) for k, v in data.items()}


def health_map(entries=None):
    live = live_models(entries)
    return {name: bool(info.get("ok")) for name, info in live.items()}


def default_entry(entries=None, live=None):
    """First healthy upstream; if none is healthy fall back to the first row."""
    entries = upstream_entries() if entries is None else entries
    live = live_models(entries) if live is None else live
    for entry in entries:
        if live.get(entry["name"], {}).get("ok"):
            return entry
    return entries[0] if entries else None


def default_port():
    entry = default_entry()
    return entry["port"] if entry else UP_PORT


# --------------------------------------------------------------------------
# Model config introspection (config.json -> normalised architecture summary)
# --------------------------------------------------------------------------
def model_config_path(directory):
    return os.path.join(directory, "config.json") if directory else None


def load_config(directory):
    """Read <model_dir>/config.json, cached by file stamp. None when unavailable."""
    path = model_config_path(directory)
    if not path:
        return None
    try:
        st = os.stat(path)
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    with LOCK:
        cached = CONFIG_CACHE.get(path)
        if cached and cached["stamp"] == stamp:
            return cached["cfg"]
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    with LOCK:
        CONFIG_CACHE[path] = {"stamp": stamp, "cfg": cfg}
    return cfg


def _family_of(architectures, model_type, text_model_type):
    blob = " ".join(list(architectures or []) + [str(model_type or ""),
                                                 str(text_model_type or "")]).lower()
    if "qwen3_5" in blob or "qwen3.5" in blob:
        return "Qwen3.5"
    if "gemma4" in blob or "gemma_4" in blob:
        return "Gemma4"
    if "gemma3" in blob:
        return "Gemma3"
    if "llama" in blob:
        return "Llama"
    if "nemotron" in blob:
        return "Nemotron"
    if "moe" in blob or "mixtral" in blob:
        return "MoE"
    return model_type or (architectures[0] if architectures else "unknown")


def summarize_config(cfg):
    """Normalise a HF config (text_config nesting included) to flat architecture fields."""
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    def pick(*keys, default=None):
        for key in keys:
            if key in text and text[key] is not None:
                return text[key]
        for key in keys:
            if key in cfg and cfg[key] is not None:
                return cfg[key]
        return default

    architectures = cfg.get("architectures") or text.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    model_type = cfg.get("model_type") or text.get("model_type")
    text_model_type = text.get("model_type") if text is not cfg else None

    hidden = _as_int(pick("hidden_size", "n_embd", "d_model"))
    layers = _as_int(pick("num_hidden_layers", "n_layer", "num_layers"))
    heads = _as_int(pick("num_attention_heads", "n_head"))
    kv_heads = _as_int(pick("num_key_value_heads", "n_key_value_heads", "num_kv_heads"))
    head_dim = _as_int(pick("head_dim")) or ((hidden // heads) if hidden and heads else None)
    inter = _as_int(pick("intermediate_size", "ffn_dim", "intermediate_dim"))
    vocab = _as_int(pick("vocab_size"))
    max_pos = _as_int(pick("max_position_embeddings", "n_positions", "max_seq_len"))
    rope_params = pick("rope_parameters", "rope_scaling")
    rope_theta = _as_float(pick("rope_theta"))
    rope_type = pick("rope_type")
    partial_rotary = _as_float(pick("partial_rotary_factor"))
    rope_theta_sliding = None
    mrope = False
    if isinstance(rope_params, dict):
        if "rope_theta" in rope_params or "rope_type" in rope_params:
            # flat form: {"rope_type": ..., "rope_theta": ...}
            rope_theta = rope_theta if rope_theta is not None else _as_float(rope_params.get("rope_theta"))
            rope_type = rope_type or rope_params.get("rope_type")
            partial_rotary = partial_rotary if partial_rotary is not None else _as_float(
                rope_params.get("partial_rotary_factor"))
            mrope = bool(rope_params.get("mrope_interleaved") or rope_params.get("mrope_section"))
        else:
            # per-layer-type form: {"full_attention": {...}, "sliding_attention": {...}}
            full = rope_params.get("full_attention") if isinstance(
                rope_params.get("full_attention"), dict) else None
            sliding = rope_params.get("sliding_attention") if isinstance(
                rope_params.get("sliding_attention"), dict) else None
            first = full or sliding or next(
                (v for v in rope_params.values() if isinstance(v, dict)), {})
            rope_theta = rope_theta if rope_theta is not None else _as_float(first.get("rope_theta"))
            rope_type = rope_type or first.get("rope_type")
            partial_rotary = partial_rotary if partial_rotary is not None else _as_float(
                first.get("partial_rotary_factor"))
            if sliding:
                rope_theta_sliding = _as_float(sliding.get("rope_theta"))

    activation = pick("hidden_act", "hidden_activation", "activation_function")
    norm_eps = _as_float(pick("rms_norm_eps", "layer_norm_eps", "norm_eps"))
    norm_type = "RMSNorm" if pick("rms_norm_eps") is not None else (
        "LayerNorm" if norm_eps is not None else None)

    tie = pick("tie_word_embeddings")
    tie = bool(tie) if tie is not None else False
    attention_bias = bool(pick("attention_bias", default=False))
    dtype = pick("dtype", "torch_dtype")

    layer_types = pick("layer_types")
    layer_types = [str(t) for t in layer_types] if isinstance(layer_types, list) else []
    layer_type_counts = {}
    for t in layer_types:
        layer_type_counts[t] = layer_type_counts.get(t, 0) + 1

    num_experts = _as_int(pick("num_experts", "num_local_experts", "n_routed_experts",
                               "num_routed_experts"))
    moe_top_k = _as_int(pick("num_experts_per_tok", "moe_top_k", "num_selected_experts",
                             "top_k_experts"))
    moe_enabled = bool(pick("enable_moe_block", default=False)) or bool(
        pick("expert_intermediate_size")) or bool(num_experts)

    vision_cfg = cfg.get("vision_config") or text.get("vision_config")
    audio_cfg = cfg.get("audio_config") or text.get("audio_config")

    summary = {
        "architectures": architectures,
        "model_type": model_type,
        "text_model_type": text_model_type,
        "family": _family_of(architectures, model_type, text_model_type),
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads or heads,
        "head_dim": head_dim,
        "global_head_dim": _as_int(pick("global_head_dim")),
        "intermediate_size": inter,
        "vocab_size": vocab,
        "max_position_embeddings": max_pos,
        "rope_theta": rope_theta,
        "rope_theta_sliding": rope_theta_sliding,
        "rope_type": rope_type,
        "partial_rotary_factor": partial_rotary,
        "mrope": mrope,
        "activation": activation,
        "norm_type": norm_type,
        "norm_eps": norm_eps,
        "tie_word_embeddings": tie,
        "attention_bias": attention_bias,
        "attention_dropout": _as_float(pick("attention_dropout")),
        "attention_k_eq_v": bool(pick("attention_k_eq_v", default=False)),
        "dtype": dtype,
        "layer_types": layer_types or None,
        "layer_type_counts": layer_type_counts or None,
        "num_experts": num_experts,
        "moe_top_k": moe_top_k,
        "moe": moe_enabled,
        "num_kv_shared_layers": _as_int(pick("num_kv_shared_layers")),
        "use_double_wide_mlp": bool(pick("use_double_wide_mlp", default=False)),
        "hidden_size_per_layer_input": _as_int(pick("hidden_size_per_layer_input")),
        "final_logit_softcapping": _as_float(pick("final_logit_softcapping")),
        "vision": bool(vision_cfg),
        "audio": bool(audio_cfg),
        "vision_config": _tower_summary(vision_cfg),
        "audio_config": _tower_summary(audio_cfg),
        "sliding_window": _as_int(pick("sliding_window")),
        "full_attention_interval": _as_int(pick("full_attention_interval")),
        "attn_output_gate": bool(pick("attn_output_gate", default=False)),
        "mtp_num_hidden_layers": _as_int(pick("mtp_num_hidden_layers")),
        "linear": {k: pick(k) for k in (
            "linear_key_head_dim", "linear_value_head_dim", "linear_num_key_heads",
            "linear_num_value_heads", "linear_conv_kernel_dim") if pick(k) is not None},
    }
    summary["attention"] = attention_summary(summary)
    summary["ffn"] = ffn_summary(summary)
    return summary


def _subset(mapping, keys):
    if not isinstance(mapping, dict):
        return None
    out = {k: mapping[k] for k in keys if k in mapping}
    return out or None


def _tower_summary(mapping):
    """Normalise vision/audio tower configs (depth vs num_hidden_layers naming)."""
    if not isinstance(mapping, dict):
        return None
    out = {}
    pairs = (("hidden_size", "hidden_size"), ("depth", "depth"),
             ("num_hidden_layers", "depth"), ("num_heads", "num_heads"),
             ("num_attention_heads", "num_heads"), ("patch_size", "patch_size"),
             ("out_hidden_size", "out_hidden_size"),
             ("intermediate_size", "intermediate_size"))
    for src, dst in pairs:
        if mapping.get(src) is not None and dst not in out:
            out[dst] = mapping[src]
    return out or None


def attention_summary(s):
    heads = s.get("num_attention_heads") or 0
    kv_heads = s.get("num_key_value_heads") or heads
    counts = s.get("layer_type_counts") or {}
    linear_layers = sum(v for k, v in counts.items() if "linear" in k)
    full_layers = sum(v for k, v in counts.items() if "linear" not in k)
    hybrid = linear_layers > 0 and full_layers > 0
    blob = f"{s.get('model_type')} {s.get('text_model_type')} {' '.join(s.get('architectures') or [])}".lower()
    if "mla" in blob:
        kind = "MLA"
    elif hybrid:
        kind = "Hybrid"
    elif heads and kv_heads and kv_heads < heads:
        kind = "MQA" if kv_heads == 1 else "GQA"
    elif heads:
        kind = "MHA"
    else:
        kind = "unknown"
    return {
        "type": kind,
        "heads": heads or None,
        "kv_heads": kv_heads or None,
        "groups": (heads // kv_heads) if heads and kv_heads and heads % kv_heads == 0 else None,
        "head_dim": s.get("head_dim"),
        "hybrid": hybrid,
        "linear_layers": linear_layers or None,
        "full_layers": full_layers or None,
        "layer_type_counts": counts or None,
        "kv_cache_ratio": (kv_heads / heads) if heads and kv_heads else None,
        "attn_output_gate": s.get("attn_output_gate"),
    }


def ffn_summary(s):
    activation = str(s.get("activation") or "")
    low = activation.lower()
    if s.get("moe"):
        return {"type": "MoE", "num_experts": s.get("num_experts"),
                "top_k": s.get("moe_top_k"), "intermediate_size": s.get("intermediate_size"),
                "gated": True}
    if "gelu" in low:
        kind = "GeGLU"
    elif "silu" in low or "swish" in low:
        kind = "SwiGLU"
    elif "relu" in low:
        kind = "ReLU"
    elif activation:
        kind = activation
    else:
        kind = "unknown"
    return {"type": kind, "gated": kind in ("GeGLU", "SwiGLU"),
            "activation": activation or None,
            "intermediate_size": s.get("intermediate_size")}


FILE_PARAM_CACHE = {}


def _safetensor_file_params(path):
    """(element count, storage bytes) of one safetensors shard, header only."""
    try:
        st = os.stat(path)
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        return None
    with LOCK:
        cached = FILE_PARAM_CACHE.get(path)
        if cached and cached["stamp"] == stamp:
            return cached["count"], cached["nbytes"]
    try:
        header, _ = _safetensors_header(path)
    except (OSError, ValueError):
        return None
    count = nbytes = 0
    for key, meta in header.items():
        if key == "__metadata__" or not isinstance(meta, dict):
            continue
        n = 1
        for dim in meta.get("shape") or []:
            n *= int(dim)
        count += n
        dtype = str(meta.get("dtype") or "").upper()
        if dtype.startswith(("F8", "I8", "U8", "BOOL")):
            nbytes += n
        elif dtype.startswith(("F32", "I32")):
            nbytes += 4 * n
        elif dtype.startswith(("F64", "I64")):
            nbytes += 8 * n
        else:
            nbytes += 2 * n
    with LOCK:
        FILE_PARAM_CACHE[path] = {"stamp": stamp, "count": count, "nbytes": nbytes}
    return count, nbytes


def count_model_params(directory):
    """Exact parameter count read from safetensors headers (no estimation)."""
    if not directory or not os.path.isdir(directory):
        return None
    files = []
    index_path = os.path.join(directory, "model.safetensors.index.json")
    if os.path.exists(index_path):
        try:
            index = json.loads(Path(index_path).read_text(encoding="utf-8"))
            weight_map = index.get("weight_map") or {}
            files = sorted({os.path.join(directory, fname) for fname in weight_map.values()})
        except (OSError, ValueError):
            files = []
    if not files:
        files = sorted(os.path.join(directory, fname)
                       for fname in os.listdir(directory) if fname.endswith(".safetensors"))
    total = nbytes = shards = 0
    for path in files:
        stats = _safetensor_file_params(path)
        if not stats:
            continue
        total += stats[0]
        nbytes += stats[1]
        shards += 1
    if not shards:
        return None
    return {"total": total, "bytes": nbytes, "mb": round(nbytes / 1024 / 1024, 1),
            "shards": shards, "source": "safetensors"}


def _special_reason(s):
    """Human readable reason for models whose parameters cannot be decomposed."""
    if s.get("moe"):
        experts = s.get("num_experts") or "?"
        top = s.get("moe_top_k")
        return f"MoE 专家结构（{experts} 个专家，top-{top if top else '?'}），专家参数未分解"
    if s.get("family") == "Gemma4":
        bits = []
        counts = s.get("layer_type_counts") or {}
        if counts:
            bits.append("、".join(f"{v}×{k}" for k, v in sorted(counts.items())))
        if s.get("num_kv_shared_layers"):
            bits.append(f"{s['num_kv_shared_layers']} 层共享 KV")
        if s.get("use_double_wide_mlp"):
            bits.append("双宽 MLP")
        if s.get("hidden_size_per_layer_input"):
            bits.append("逐层输入嵌入")
        extra = ("：" + "，".join(bits)) if bits else ""
        return f"Gemma4 特殊结构{extra}，未做参数分解"
    counts = s.get("layer_type_counts") or {}
    if counts and any(k != "full_attention" for k in counts):
        kinds = "、".join(f"{k}×{v}" for k, v in sorted(counts.items()))
        extra = ""
        if s.get("mtp_num_hidden_layers"):
            extra += f"，另有 {s['mtp_num_hidden_layers']} 层 MTP 投机模块"
        if s.get("vision"):
            extra += "，并含视觉编码器"
        if s.get("audio"):
            extra += "，并含音频编码器"
        return f"混合注意力层（{kinds}，各层参数形状不同{extra}），未做参数分解"
    return "结构不符合标准 dense Transformer，未做参数分解"


def param_breakdown(s, directory=None):
    """Exact parameter decomposition, or {supported: false, reason} when not derivable."""
    empty = {"supported": False, "rows": [], "total": None, "per_layer": None,
             "attention": None, "mlp": None, "bf16_mb": None, "measured": None}
    measured = count_model_params(directory) if directory else None
    empty["measured"] = measured
    if not s:
        return {**empty, "reason": "未找到 config.json（模型目录不存在或尚未下载）"}
    if s.get("moe") or s.get("family") == "Gemma4" or (
            (s.get("layer_type_counts") or {})
            and any(k != "full_attention" for k in s["layer_type_counts"])):
        return {**empty, "reason": _special_reason(s)}

    h = s.get("hidden_size")
    layers = s.get("num_hidden_layers")
    heads = s.get("num_attention_heads")
    kv_heads = s.get("num_key_value_heads") or heads
    inter = s.get("intermediate_size")
    vocab = s.get("vocab_size")
    head_dim = s.get("head_dim") or ((h // heads) if h and heads else None)
    if not all(isinstance(v, int) and v > 0 for v in (h, layers, heads, inter, vocab)) or not head_dim:
        return {**empty, "reason": "config 缺少 hidden_size / num_hidden_layers / num_attention_heads / "
                                   "intermediate_size / vocab_size 等关键字段"}
    ffn = s.get("ffn") or {}
    gated = bool(ffn.get("gated"))
    tied = bool(s.get("tie_word_embeddings"))
    ffn_name = ffn.get("type") or "FFN"

    q = h * heads * head_dim
    k = h * kv_heads * head_dim
    v = k
    o = heads * head_dim * h
    attn = q + k + v + o
    if gated:
        mlp = 3 * h * inter          # gate / up / down
        ffn_note = "gate / up / down 三矩阵"
    else:
        mlp = 2 * h * inter          # up / down
        ffn_note = "up / down 两矩阵"
    norm_params = 2 * h
    per_layer = attn + mlp + norm_params

    embed = vocab * h
    lm_head = 0 if tied else vocab * h
    norms = layers * h + h
    total = per_layer * layers + embed + lm_head + h

    norm_name = s.get("norm_type") or "RMSNorm"
    rows = [
        {"name": "Token Embedding", "shape": f"{vocab} × {h}", "count": embed,
         "kind": "embed", "note": "与 LM Head 共享权重" if tied else "独立权重"},
        {"name": f"注意力 Q/K/V/O × {layers}",
         "shape": f"Q {h}→{heads*head_dim} · K/V {h}→{kv_heads*head_dim} · O →{h}",
         "count": attn * layers, "kind": "attn",
         "note": f"{s['attention']['type']} {heads} Q / {kv_heads} KV，head_dim {head_dim}"},
        {"name": f"{ffn_name} FFN × {layers}", "shape": f"{h}→{inter}→{h}", "count": mlp * layers,
         "kind": "ffn", "note": ffn_note},
        {"name": f"{norm_name} × {layers * 2 + 1}", "shape": f"{h}", "count": norms,
         "kind": "norm", "note": "pre-norm，每层 2 个 + 末端 1 个"},
        {"name": "LM Head", "shape": f"{vocab} × {h}", "count": lm_head,
         "kind": "head", "note": "tied，0 额外参数" if tied else ""},
    ]
    return {
        "supported": True,
        "reason": None,
        "rows": rows,
        "total": total,
        "per_layer": per_layer,
        "attention": attn,
        "mlp": mlp,
        "vocab": vocab,
        "hidden": h,
        "inter": inter,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "tied": tied,
        "bf16_mb": round(total * 2 / 1024 / 1024, 1),
        "measured": measured,
    }


def build_model_entry(entry, live):
    """Everything /study/api/models reports for one registry row."""
    name = entry["name"]
    info = live.get(name) or {}
    cfg = load_config(entry["path"])
    summary = summarize_config(cfg) if cfg else None

    max_len = _as_int(info.get("max_model_len"))
    source = "live" if max_len else None
    if not max_len and entry.get("max_model_len"):
        max_len, source = entry["max_model_len"], "registry"
    if not max_len and summary and summary.get("max_position_embeddings"):
        max_len, source = summary["max_position_embeddings"], "config"

    data = {
        "name": name,
        "port": entry["port"],
        "path": entry["path"],
        "label": entry.get("label") or name,
        "healthy": bool(info.get("ok")),
        "served_name": info.get("served_name") or name,
        "live_models": [c.get("id") for c in (info.get("models") or [])],
        "max_model_len": max_len,
        "max_model_len_source": source,
        "config_found": bool(cfg),
        "dir_exists": bool(entry["path"] and os.path.isdir(entry["path"])),
        "legacy": bool(entry.get("legacy")),
        "launch": entry.get("launch") or {},
        "notes": entry.get("notes"),
        "params": param_breakdown(summary, entry["path"]) if summary else param_breakdown(None, entry["path"]),
    }
    if summary:
        data.update(summary)
    else:
        data.update({"architectures": [], "model_type": None, "family": "unknown",
                     "attention": None, "ffn": None})
    return data


def models_payload():
    entries = upstream_entries()
    live = live_models(entries)
    models = [build_model_entry(entry, live) for entry in entries]
    default = default_entry(entries, live)
    return {
        "object": "list",
        "generated_at": time.time(),
        "default": default["name"] if default else None,
        "models": models,
    }


def model_dir():
    """Recover a served model directory from the vLLM process command line (legacy)."""
    pid = vllm_pid()
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as fh:
            raw = fh.read()
    except OSError:
        return None
    for part in raw.split(b"\0"):
        text = part.decode("utf-8", "replace")
        if text.startswith("/") and os.path.isdir(text):
            return text
    return None


def legacy_model_payload(entry=None):
    """Old /study/api/model payload: default / first healthy model."""
    if entry is None:
        entry = default_entry()
    if entry is None:
        return None
    cfg = load_config(entry["path"])
    if cfg is None:
        return None
    summary = summarize_config(cfg)
    params = param_breakdown(summary, entry["path"])
    return {
        "dir": entry["path"],
        "name": entry["name"],
        "label": entry.get("label") or entry["name"],
        "multi": True,
        "model_type": summary.get("model_type"),
        "architectures": summary.get("architectures"),
        "activation": summary.get("activation"),
        "norm_eps": summary.get("norm_eps"),
        "rope_theta": summary.get("rope_theta"),
        "max_position": summary.get("max_position_embeddings"),
        "dtype": summary.get("dtype"),
        "measured": params.get("measured"),
        "breakdown": params if params.get("supported") else None,
        "breakdown_reason": params.get("reason"),
    }


# --------------------------------------------------------------------------
# Real embedding lookup (reads the safetensors weights directly, no torch)
# --------------------------------------------------------------------------
EMB_CACHE = {}   # safetensors path -> (header, data_base)


def _safetensors_header(path):
    cached = EMB_CACHE.get(path)
    if cached is not None:
        return cached
    with open(path, "rb") as fh:
        size = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(size).decode("utf-8"))
    cached = (header, 8 + size)
    EMB_CACHE[path] = cached
    return cached


def _embedding_dir(model_name=None):
    """Model directory for the requested (or default healthy) model."""
    entries = upstream_entries()
    entry = None
    if model_name:
        wanted = model_name.strip().lower()
        for cand in entries:
            if cand["name"].lower() == wanted or (cand.get("label") or "").lower() == wanted:
                entry = cand
                break
    if entry is None:
        entry = default_entry(entries)
    if entry and entry.get("path") and os.path.isdir(entry["path"]):
        return entry["path"]
    return model_dir()


def _find_embed_tensor(directory):
    """Locate the embedding matrix, supporting sharded safetensors + tied LM head."""
    if not directory:
        return None, None
    index_path = os.path.join(directory, "model.safetensors.index.json")
    weight_map = {}
    if os.path.exists(index_path):
        try:
            index = json.loads(Path(index_path).read_text(encoding="utf-8"))
            weight_map = index.get("weight_map") or {}
        except (OSError, ValueError):
            weight_map = {}
    candidates = []
    for key, fname in weight_map.items():
        if key.endswith("embed_tokens.weight"):
            candidates.append((key, os.path.join(directory, fname)))
    if not candidates:
        shards = sorted(f for f in os.listdir(directory) if f.endswith(".safetensors"))
        for fname in shards:
            path = os.path.join(directory, fname)
            try:
                header, _ = _safetensors_header(path)
            except (OSError, ValueError):
                continue
            for key in header:
                if key.endswith("embed_tokens.weight"):
                    candidates.append((key, path))
    if not candidates:
        return None, None

    def rank(item):
        key = item[0]
        return (0 if key == "model.embed_tokens.weight" else 1, len(key))

    key, path = sorted(candidates, key=rank)[0]
    header, _ = _safetensors_header(path)
    return path, header.get(key)


def embedding_vector(token_id, model_name=None):
    directory = _embedding_dir(model_name)
    if not directory:
        return None
    try:
        path, meta = _find_embed_tensor(directory)
        if not meta:
            return None
        header, base = _safetensors_header(path)
        vocab, hidden = int(meta["shape"][0]), int(meta["shape"][1])
        if not 0 <= token_id < vocab:
            return None
        dtype = str(meta.get("dtype") or "").upper()
        if dtype == "BF16":
            row_bytes = hidden * 2
        elif dtype in ("F16", "FP16", "HALF"):
            row_bytes = hidden * 2
        elif dtype in ("F32", "FP32", "FLOAT"):
            row_bytes = hidden * 4
        else:
            return None
        with open(path, "rb") as fh:
            fh.seek(base + int(meta["data_offsets"][0]) + token_id * row_bytes)
            buf = fh.read(row_bytes)
        if dtype == "BF16":
            raw = np.frombuffer(buf, dtype="<u2")
            vec = (raw.astype(np.uint32) << 16).view(np.float32)
        elif row_bytes == hidden * 2:
            vec = np.frombuffer(buf, dtype="<f2").astype(np.float32)
        else:
            vec = np.frombuffer(buf, dtype="<f4")
        return vec
    except (OSError, ValueError, KeyError):
        return None


def new_delta_state():
    return {
        "prev_gen_tokens": None,
        "prev_prompt_tokens": None,
        "prev_requests": None,
        "prev_ts": None,
        "gen_tps": 0.0,
        "prompt_tps": 0.0,
        "req_tps": 0.0,
        "kv_peak": 0.0,
    }


def build_snapshot(entry=None):
    """One metrics snapshot.  `entry` defaults to the first healthy registry row.

    Deltas (tok/s, req/s) and kv_peak are tracked **per model** so that switching the
    selected model on the deploy page does not blend two instances' counters.
    """
    primary = entry if entry is not None else default_entry()
    port = primary["port"] if primary else UP_PORT
    model_name = primary["name"] if primary else None
    raw = fetch_metrics_text(port=port)
    if not raw:
        return None
    s = parse_metrics(raw)
    now = time.time()

    gen_tok = msum(s, "vllm:generation_tokens_total")
    prompt_tok = msum(s, "vllm:prompt_tokens_total")
    running = msum(s, "vllm:num_requests_running")
    waiting = msum(s, "vllm:num_requests_waiting")
    kv = msum(s, "vllm:kv_cache_usage_perc")
    success = msum(s, "vllm:request_success_total")
    preempt = msum(s, "vllm:num_preemptions_total")

    key = model_name or "_default"
    with LOCK:
        ms = MODEL_DELTA.get(key)
        if ms is None:
            ms = MODEL_DELTA[key] = new_delta_state()
        if ms["prev_gen_tokens"] is not None and ms["prev_ts"]:
            dt = max(now - ms["prev_ts"], 1e-6)
            ms["gen_tps"] = (gen_tok - ms["prev_gen_tokens"]) / dt
            ms["prompt_tps"] = (prompt_tok - ms["prev_prompt_tokens"]) / dt
            prev_req = ms["prev_requests"] if ms["prev_requests"] is not None else STATE["requests"]
            ms["req_tps"] = (STATE["requests"] - prev_req) / dt
        ms["prev_gen_tokens"] = gen_tok
        ms["prev_prompt_tokens"] = prompt_tok
        ms["prev_requests"] = STATE["requests"]
        ms["prev_ts"] = now
        gw = {
            "requests": STATE["requests"],
            "chat_requests": STATE["chat_requests"],
            "errors": STATE["errors"],
            "inflight": STATE["inflight"],
            "gen_tps": round(ms["gen_tps"], 2),
            "prompt_tps": round(ms["prompt_tps"], 2),
            "req_tps": round(ms["req_tps"], 3),
        }

    prefix_q = msum(s, "vllm:prefix_cache_queries_total")
    prefix_h = msum(s, "vllm:prefix_cache_hits_total")
    with LOCK:
        ms["kv_peak"] = max(ms["kv_peak"], kv)
        kv_peak = ms["kv_peak"]
        # 全局峰值仍保留：压测 watcher 等旧调用方在用
        STATE["kv_peak"] = max(STATE["kv_peak"], kv)
    gpu = gpu_stats()
    pid = vllm_pid(port)

    return {
        "ts": now,
        "model": model_name,
        "upstream": {"host": UP_HOST, "port": port, "pid": pid,
                     "model": model_name,
                     "rss_mb": vllm_rss_mb(pid)},
        "vllm": {
            "running": running,
            "waiting": waiting,
            "kv_cache": kv,
            "kv_cache_peak": kv_peak,
            "generation_tokens": gen_tok,
            "prompt_tokens": prompt_tok,
            "success": success,
            "preemptions": preempt,
            "prefix_hit_rate": (prefix_h / prefix_q) if prefix_q else None,
            "cache_info": s.get("vllm:cache_config_info", []),
            "ttft": hist(s, "vllm:time_to_first_token_seconds"),
            "itl": hist(s, "vllm:inter_token_latency_seconds"),
            "e2e": hist(s, "vllm:e2e_request_latency_seconds"),
            "queue_time": hist(s, "vllm:request_queue_time_seconds"),
            "prefill": hist(s, "vllm:request_prefill_time_seconds"),
            "decode": hist(s, "vllm:request_decode_time_seconds"),
            "tpot": hist(s, "vllm:request_time_per_output_token_seconds"),
            "prompt_len": hist(s, "vllm:request_prompt_tokens"),
            "gen_len": hist(s, "vllm:request_generation_tokens"),
        },
        "gateway": gw,
        "gpu": gpu,
    }


SAMPLER_STOP = threading.Event()


def snapshot_point(snap):
    """曲线点：采样器与按需取数共用，保证两条路径的点形状一致。"""
    ttft = snap["vllm"]["ttft"] or {}
    return {
        "ts": snap["ts"],
        "ttft": (ttft.get("avg", 0) or 0) * 1000,
        "ttft_p95": (ttft.get("p95", 0) or 0) * 1000,
        "tps": snap["gateway"]["gen_tps"],
        "running": snap["vllm"]["running"],
        "waiting": snap["vllm"]["waiting"],
        "kv": snap["vllm"]["kv_cache"] * 100,
        "gpu": (snap["gpu"] or {}).get("util", 0),
    }


def record_snapshot(snap, is_primary=False):
    """把一份快照写进「按模型」的历史与缓存。"""
    global LAST_SNAPSHOT
    name = snap.get("model") or "_default"
    point = snapshot_point(snap)
    with LOCK:
        HISTORY_BY_MODEL.setdefault(name, deque(maxlen=180)).append(point)
        SNAP_BY_MODEL[name] = snap
        if is_primary:
            HISTORY.append(point)
            LAST_SNAPSHOT = snap     # atomic rebind: readers never see a half-updated dict


def sampler():
    while not SAMPLER_STOP.is_set():
        try:
            entries = upstream_entries()
            live = live_models(entries)
            primary = default_entry(entries, live)
            targets = [e for e in entries if live.get(e["name"], {}).get("ok")]
            if not targets and primary:
                targets = [primary]
            for entry in targets:
                snap = build_snapshot(entry)
                if snap:
                    record_snapshot(
                        snap, is_primary=bool(primary and entry["name"] == primary["name"]))
        except Exception as exc:  # noqa: BLE001 - 采样失败不能拖垮网关
            print(f"[sampler] {type(exc).__name__}: {exc}", flush=True)
        time.sleep(2)


LAST_SNAPSHOT = {}


# --------------------------------------------------------------------------
# Benchmark
# --------------------------------------------------------------------------
FILLER = ("The quick brown fox jumps over the lazy dog while the early morning "
          "sun rises slowly over the quiet village and the river keeps flowing. ")


def build_prompt(n_tokens):
    if n_tokens <= 8:
        return "Hello"
    words = FILLER.split()
    need = int(n_tokens * 1.3)
    reps = max(1, need // len(words) + 1)
    return " ".join((words * reps)[:need])


def run_one(model, prompt, max_tokens, port=None):
    with LOCK:
        STATE["requests"] += 1
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(UP_HOST, port or _port_for_model(model)[0], timeout=600)
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    conn.request("POST", "/v1/completions", body=payload,
                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    resp = conn.getresponse()
    ttft = None
    last = None
    gaps = []
    usage = None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        try:
            obj = json.loads(body)
        except ValueError:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices and choices[0].get("text"):
            now = time.perf_counter()
            if ttft is None:
                ttft = now - t0
            else:
                gaps.append(now - last)
            last = now
    end = time.perf_counter()
    conn.close()
    tokens = (usage or {}).get("completion_tokens") or (len(gaps) + (1 if ttft else 0))
    prompt_tokens = (usage or {}).get("prompt_tokens") or 0
    return {
        "ttft": ttft,
        "e2e": end - t0,
        "itl": (sum(gaps) / len(gaps)) if gaps else None,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "ok": ttft is not None and tokens > 0,
    }


def pct(values, p):
    if not values:
        return None
    vs = sorted(values)
    k = (len(vs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vs) - 1)
    return vs[lo] + (vs[hi] - vs[lo]) * (k - lo)


def summarize(values):
    vs = [v for v in values if v is not None]
    if not vs:
        return None
    return {
        "avg": sum(vs) / len(vs),
        "p50": pct(vs, 0.5),
        "p95": pct(vs, 0.95),
        "min": min(vs),
        "max": max(vs),
    }


def _watch_until(stop, sink, port=None):
    """High-frequency sampler used while a benchmark runs (2 s cadence is too coarse)."""
    kv = running = 0.0
    while not stop.is_set():
        raw = fetch_metrics_text(timeout=2, port=port)
        if raw:
            s = parse_metrics(raw)
            kv = max(kv, msum(s, "vllm:kv_cache_usage_perc"))
            running = max(running, msum(s, "vllm:num_requests_running"))
        time.sleep(0.2)
    sink["kv"] = kv
    sink["running"] = running
    with LOCK:
        STATE["kv_peak"] = max(STATE["kv_peak"], kv)


def run_bench_job(job_id, cfg):
    job = BENCH[job_id]
    prompt = build_prompt(cfg["prompt_tokens"])
    total = cfg["num_requests"]
    entry = default_entry()
    model = cfg.get("model") or (entry["name"] if entry else "default")
    port = _port_for_model(model)[0]
    rows = []
    t_start = time.perf_counter()

    sink = {}
    stop_evt = threading.Event()
    watcher = threading.Thread(target=_watch_until, args=(stop_evt, sink, port), daemon=True)
    watcher.start()

    def task(idx):
        try:
            r = run_one(model, prompt, cfg["max_tokens"], port)
            r["idx"] = idx
            return r
        except Exception as e:  # noqa: BLE001
            return {"idx": idx, "ok": False, "error": repr(e), "ttft": None,
                    "e2e": None, "itl": None, "tokens": 0, "prompt_tokens": 0}

    with ThreadPoolExecutor(max_workers=cfg["concurrency"]) as pool:
        futures = [pool.submit(task, i) for i in range(total)]
        for fut in futures:
            rows.append(fut.result())
            with LOCK:
                job["done"] = len(rows)

    stop_evt.set()
    watcher.join(timeout=2)

    wall = time.perf_counter() - t_start
    ok = [r for r in rows if r["ok"]]
    out_tokens = sum(r["tokens"] for r in ok)
    prompt_tokens = sum(r["prompt_tokens"] for r in ok)

    result = {
        "config": cfg,
        "wall_s": round(wall, 3),
        "ok": len(ok),
        "failed": len(rows) - len(ok),
        "output_tokens": out_tokens,
        "prompt_tokens": prompt_tokens,
        "output_tps": round(out_tokens / wall, 2) if wall else 0,
        "request_tps": round(len(ok) / wall, 3) if wall else 0,
        "stream_speed": round(out_tokens / sum(r["e2e"] for r in ok), 2) if ok else 0,
        "ttft": summarize([r["ttft"] for r in ok]),
        "itl": summarize([r["itl"] for r in ok]),
        "e2e": summarize([r["e2e"] for r in ok]),
        "kv_peak": sink.get("kv", 0.0),
        "peak_running": sink.get("running", 0.0),
        "per_request": sorted(rows, key=lambda r: r["idx"])[:60],
    }
    with LOCK:
        job["status"] = "done"
        job["result"] = result
        job["ended"] = time.time()


# --------------------------------------------------------------------------
# Deployment control（部署管理页：按注册表启停模型）
# --------------------------------------------------------------------------
DEPLOY = {"job": None}
DEPLOY_LOCK = threading.Lock()


def _deploy_job_view(job):
    """JSON 友好的任务视图（去掉内部对象，日志截断）。"""
    return {
        "id": job.get("id"),
        "model": job.get("model"),
        "action": job.get("action"),
        "status": job.get("status"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "exit_code": job.get("exit_code"),
        "log": list(job.get("log") or []),
    }


def deploy_job():
    job = DEPLOY.get("job")
    return _deploy_job_view(job) if job else None


def _deploy_worker(job, model, action):
    """跑 scripts/start-model.sh | stop-model.sh，把输出逐行收进 job["log"]。"""
    script = SCRIPTS_DIR / DEPLOY_ACTIONS[action]
    try:
        job["status"] = "running"
        proc = subprocess.Popen(
            ["bash", str(script), model],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            bufsize=1, cwd=str(BASE), errors="replace",
        )
        for line in proc.stdout or []:
            job["log"].append(line.rstrip("\n"))
        rc = proc.wait()
        job["exit_code"] = rc
        healthy = bool(live_models().get(model, {}).get("ok"))
        if rc == 0:
            job["status"] = "done"
        else:
            job["status"] = "error"
            job["log"].append(f"[deploy] 退出码 {rc}（healthy={healthy}）")
    except Exception as exc:  # noqa: BLE001
        job["status"] = "error"
        job["exit_code"] = -1
        job["log"].append(f"[deploy] {type(exc).__name__}: {exc}")
    finally:
        job["finished_at"] = time.time()
        # 立刻刷新一次指标缓存，页面不用等下一个采样周期
        try:
            entry = next((m for m in registry_models() if m["name"] == model), None)
            if entry:
                snap = build_snapshot(entry)
                if snap:
                    record_snapshot(snap)
        except Exception:  # noqa: BLE001
            pass


def start_deploy(model, action):
    """返回 (job_view, error)。error 是 (code, message)。"""
    if action not in DEPLOY_ACTIONS:
        return None, (400, f"action 必须是 {sorted(DEPLOY_ACTIONS)}")
    script = SCRIPTS_DIR / DEPLOY_ACTIONS[action]
    if not script.is_file():
        return None, (500, f"脚本不存在：{script}")
    names = [m["name"] for m in registry_models()]
    if model not in names:
        return None, (400, f"未知模型 {model!r}（注册表可选：{', '.join(names) or '空'}）")
    with DEPLOY_LOCK:
        cur = DEPLOY.get("job")
        if cur and cur.get("status") in ("queued", "running"):
            return None, (409, f"已有部署任务在跑：{cur['model']} {cur['action']}")
        job = {
            "id": uuid.uuid4().hex[:8],
            "model": model,
            "action": action,
            "status": "queued",
            "started_at": time.time(),
            "finished_at": None,
            "exit_code": None,
            "log": deque(maxlen=DEPLOY_LOG_MAX),
        }
        DEPLOY["job"] = job
    threading.Thread(target=_deploy_worker, args=(job, model, action), daemon=True).start()
    return _deploy_job_view(job), None


def deploy_overview():
    """部署管理页首屏：注册表 + 健康状态 + 部署参数 + 当前任务 + GPU。"""
    payload = models_payload()
    models = []
    for m in payload.get("models") or []:
        params = m.get("params") or {}
        measured = params.get("measured")
        if isinstance(measured, dict):
            measured_total = measured.get("total")
            measured_mb = measured.get("mb")
        else:
            measured_total, measured_mb = measured, None
        models.append({
            "name": m.get("name"),
            "label": m.get("label"),
            "port": m.get("port"),
            "path": m.get("path"),
            "healthy": m.get("healthy"),
            "served_name": m.get("served_name"),
            "max_model_len": m.get("max_model_len"),
            "max_model_len_source": m.get("max_model_len_source"),
            "family": m.get("family"),
            "architectures": m.get("architectures") or [],
            "dir_exists": m.get("dir_exists"),
            "launch": m.get("launch") or {},
            "notes": m.get("notes"),
            "params_total": params.get("total"),
            "params_measured": measured_total,
            "params_measured_mb": measured_mb,
            "params_supported": params.get("supported"),
            "bf16_mb": params.get("bf16_mb") or measured_mb,
            "config_found": m.get("config_found"),
        })
    return {
        "generated_at": time.time(),
        "default": payload.get("default"),
        "models": models,
        "job": deploy_job(),
        "gpu": gpu_stats(),
        "actions": sorted(DEPLOY_ACTIONS),
    }


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "vllm-gateway/1.0"

    def log_message(self, fmt, *args):
        pass

    # ---- helpers -------------------------------------------------------
    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_html(self, text, code=200):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_docs_file(self, rel, content_type, suffixes):
        """Read-only static files under docs/ (explicit suffix whitelist,
        no path traversal).  Used for /data/*.json snapshots and runtime.js."""
        rel = unquote(rel or "")
        if ("\\" in rel or "\x00" in rel or rel.startswith("/")
                or any(part in ("", ".", "..") for part in rel.split("/"))):
            self.send_json({"error": "static file: invalid path"}, 404)
            return
        if not rel.lower().endswith(tuple(suffixes)):
            self.send_json({"error": "static file: unsupported type", "path": rel}, 404)
            return
        root = DOCS.resolve()
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            self.send_json({"error": "static file: invalid path"}, 404)
            return
        try:
            body = candidate.read_bytes()
        except OSError:
            self.send_json({"error": "static file: not found", "path": rel}, 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        # runtime.js uses this marker to tell live-gateway data apart from a
        # plain static file server without probing 404 URLs.
        self.send_header("X-LLM-Env", "live")
        self.end_headers()
        self.wfile.write(body)

    def read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if getattr(self, "_body_cache", None) is not None:
            return self._body_cache
        self._body_cache = self.rfile.read(length) if length else b""
        return self._body_cache

    def query_params(self):
        params = {}
        if "?" in self.path:
            for part in self.path.split("?", 1)[1].split("&"):
                if "=" in part:
                    key, value = part.split("=", 1)
                    params[key] = value
        return params

    def request_model(self, body):
        """Model name from the JSON body; falls back to /v1/models/<id> path suffix."""
        if body:
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                value = payload.get("model")
                if isinstance(value, str) and value.strip():
                    return value.strip()
        path = self.path.split("?")[0].rstrip("/")
        prefix = "/v1/models/"
        if path.startswith(prefix) and len(path) > len(prefix):
            return path[len(prefix):].split("/")[0]
        return None

    def route_upstream(self, body):
        """Pick the upstream port for a proxy request -> (port, entry, route_kind, model)."""
        model = self.request_model(body)
        entries = upstream_entries()
        live = live_models(entries) if model else {}
        if model:
            wanted = model.lower()
            for entry in entries:
                names = {entry["name"].lower(), (entry.get("label") or "").lower()}
                live_ids = {str(card.get("id", "")).lower()
                            for card in (live.get(entry["name"], {}).get("models") or [])}
                if wanted in names or wanted in live_ids:
                    return entry["port"], entry, "model", model
        entry = default_entry(entries)
        if entry:
            return entry["port"], entry, ("fallback" if model else "default"), model
        return UP_PORT, None, "legacy", model

    def aggregated_models(self):
        """GET /v1/models: merge the model cards of every healthy upstream."""
        entries = upstream_entries()
        live = live_models(entries)
        data, seen = [], set()
        for entry in entries:
            info = live.get(entry["name"]) or {}
            if not info.get("ok"):
                continue
            for card in info.get("models") or []:
                model_id = str(card.get("id"))
                if model_id in seen:
                    continue
                seen.add(model_id)
                data.append(card)
        return {"object": "list", "data": data}

    # ---- routing -------------------------------------------------------
    def do_GET(self):
        self._body_cache = None
        path = self.path.split("?")[0]
        clean = path.rstrip("/") or "/"
        if clean in PAGES:
            page = DOCS / PAGES[clean]
            try:
                self.send_html(page.read_text(encoding="utf-8"))
            except OSError:
                self.send_html(
                    "<h1 style=\"font-family:system-ui;color:#8b93a3\">"
                    f"{PAGES[clean]} 尚未生成</h1>", 503)
            return
        # ---- read-only static data (static-deployable pages) --------------
        # docs/data/*.json: snapshots used by runtime.js in static mode, and
        # also readable in live mode so pages can always fetch('data/x.json').
        # The /study/data/ alias exists because pages are served at nested
        # paths (e.g. /study/kvcache), where the required relative
        # `data/xxx.json` resolves to /study/data/xxx.json.
        for prefix, base in (("/data/", "data/"), ("/study/data/", "data/")):
            if path.startswith(prefix):
                self.send_docs_file(base + path[len(prefix):],
                                    "application/json; charset=utf-8", (".json",))
                return
        # runtime.js itself is loaded with the relative path assets/runtime.js;
        # at /study/<page> that resolves to /study/assets/runtime.js.
        if path in ("/assets/runtime.js", "/study/assets/runtime.js"):
            self.send_docs_file("assets/runtime.js",
                                "application/javascript; charset=utf-8", (".js",))
            return
        # 共享基础样式：页面用相对路径 assets/base.css，在 /study/<page> 下解析为
        # /study/assets/base.css；静态站里就是 docs/assets/base.css。
        if path in ("/assets/base.css", "/study/assets/base.css"):
            self.send_docs_file("assets/base.css",
                                "text/css; charset=utf-8", (".css",))
            return
        if clean == "/v1/models":
            self.send_json(self.aggregated_models())
            return
        if clean.startswith("/v1/models/"):
            model_id = clean[len("/v1/models/"):].strip("/")
            for card in self.aggregated_models()["data"]:
                if str(card.get("id")) == model_id:
                    self.send_json(card)
                    return
            self.send_json({"error": {"message": f"The model `{model_id}` does not exist",
                                      "type": "NotFoundError", "param": "model", "code": 404}}, 404)
            return
        if path == "/study/api/models":
            self.send_json(models_payload())
            return
        if path == "/study/api/embed":
            params = self.query_params()
            try:
                tid = int(params.get("token_id", ""))
            except ValueError:
                self.send_json({"error": "token_id required"}, 400)
                return
            model_name = params.get("model")
            vec = embedding_vector(tid, model_name)
            if vec is None:
                self.send_json({"error": "embedding unavailable", "model": model_name}, 404)
                return
            self.send_json({
                "token_id": tid,
                "model": model_name,
                "dim": int(vec.shape[0]),
                "norm": round(float(np.linalg.norm(vec)), 4),
                "mean": round(float(vec.mean()), 5),
                "std": round(float(vec.std()), 5),
                "min": round(float(vec.min()), 4),
                "max": round(float(vec.max()), 4),
                "vector": [round(float(x), 5) for x in vec],
            })
            return
        if path == "/study/api/model":
            wanted = self.query_params().get("model")
            entry = None
            if wanted:
                for cand in upstream_entries():
                    if cand["name"].lower() == wanted.lower():
                        entry = cand
                        break
            info = legacy_model_payload(entry)
            if not info:
                self.send_json({"error": "model config unavailable"}, 503)
                return
            self.send_json(info)
            return
        if path == "/study/api/metrics":
            wanted = self.query_params().get("model")
            if wanted:
                entry = None
                for cand in upstream_entries():
                    if cand["name"].lower() == wanted.lower():
                        entry = cand
                        break
                if not entry:
                    self.send_json({"error": f"unknown model {wanted!r}", "model": wanted}, 404)
                    return
                with LOCK:
                    snap = SNAP_BY_MODEL.get(entry["name"])
                    hist_points = list(HISTORY_BY_MODEL.get(entry["name"]) or [])
                if snap is None:
                    snap = build_snapshot(entry)
                    if snap is None:
                        self.send_json({
                            "model": entry["name"],
                            "error": "该模型当前没有可抓取的 /metrics（实例未运行或刚启动）",
                            "models_health": health_map(),
                        }, 503)
                        return
                    record_snapshot(snap)
                    with LOCK:
                        hist_points = list(HISTORY_BY_MODEL.get(entry["name"]) or [])
                snap = dict(snap)
            else:
                with LOCK:
                    hist_points = list(HISTORY)
                snap = dict(LAST_SNAPSHOT)
            with LOCK:
                jobs = [self.job_view(BENCH[i]) for i in BENCH_ORDER[-10:]]
            snap["history"] = hist_points
            snap["bench_history"] = jobs
            snap["models_health"] = health_map()
            self.send_json(snap)
            return
        if path == "/study/api/deploy":
            self.send_json(deploy_overview())
            return
        if path == "/study/api/bench":
            qs = self.path.split("id=", 1)
            if len(qs) == 2:
                job = BENCH.get(qs[1].split("&")[0])
                if not job:
                    self.send_json({"error": "unknown job"}, 404)
                    return
                self.send_json(self.job_view(job))
                return
            with LOCK:
                jobs = [self.job_view(BENCH[i]) for i in BENCH_ORDER[-20:]]
            self.send_json({"jobs": jobs})
            return
        if path.startswith("/api/"):
            self.proxy("GET", EVAL_PORT)
            return
        self.proxy("GET")

    def do_POST(self):
        self._body_cache = None
        path = self.path.split("?")[0]
        if path == "/study/api/deploy":
            try:
                body = json.loads(self.read_body() or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("object expected")
            except ValueError:
                self.send_json({"error": "invalid JSON body"}, 400)
                return
            model = str(body.get("model") or "").strip()
            action = str(body.get("action") or "").strip().lower()
            if not model:
                self.send_json({"error": "model required"}, 400)
                return
            job, err = start_deploy(model, action)
            if err:
                self.send_json({"error": err[1]}, err[0])
                return
            self.send_json({"job": job})
            return
        if path == "/study/api/bench":
            try:
                cfg = json.loads(self.read_body() or b"{}")
                if not isinstance(cfg, dict):
                    raise ValueError("object expected")
            except ValueError:
                self.send_json({"error": "invalid JSON body"}, 400)
                return
            default = default_entry()
            cfg = {
                "concurrency": max(1, min(int(cfg.get("concurrency", 4)), 64)),
                "num_requests": max(1, min(int(cfg.get("num_requests", 8)), 200)),
                "max_tokens": max(1, min(int(cfg.get("max_tokens", 128)), 1024)),
                "prompt_tokens": max(0, min(int(cfg.get("prompt_tokens", 128)), 4000)),
                "model": cfg.get("model") or (default["name"] if default else "default"),
            }
            job_id = uuid.uuid4().hex[:8]
            with LOCK:
                BENCH[job_id] = {"id": job_id, "status": "running", "done": 0,
                                 "total": cfg["num_requests"], "cfg": cfg,
                                 "started": time.time(), "result": None}
                BENCH_ORDER.append(job_id)
            threading.Thread(target=run_bench_job, args=(job_id, cfg), daemon=True).start()
            self.send_json({"id": job_id, "config": cfg})
            return
        if path.startswith("/api/"):
            self.proxy("POST", EVAL_PORT)
            return
        self.proxy("POST")

    def do_DELETE(self):
        self._body_cache = None
        if self.path.split("?")[0].startswith("/api/"):
            self.proxy("DELETE", EVAL_PORT)
            return
        self.proxy("DELETE")

    def do_PUT(self):
        self._body_cache = None
        if self.path.split("?")[0].startswith("/api/"):
            self.proxy("PUT", EVAL_PORT)
            return
        self.proxy("PUT")

    def do_OPTIONS(self):
        self._body_cache = None
        if self.path.split("?")[0].startswith("/api/"):
            self.proxy("OPTIONS", EVAL_PORT)
            return
        self.proxy("OPTIONS")

    def do_PATCH(self):
        self._body_cache = None
        if self.path.split("?")[0].startswith("/api/"):
            self.proxy("PATCH", EVAL_PORT)
            return
        self.proxy("PATCH")

    def job_view(self, job):
        out = {
            "id": job["id"], "status": job["status"], "done": job["done"],
            "total": job["total"], "config": job["cfg"],
            "elapsed": round(time.time() - job["started"], 1),
        }
        if job.get("result"):
            out["result"] = job["result"]
        return out

    # ---- proxy ---------------------------------------------------------
    def proxy(self, method, port=None):
        body = self.read_body()
        model = None
        entry = None
        if port is None:
            port, entry, route_kind, model = self.route_upstream(body)
        else:
            route_kind = "fixed:%s" % port
        model = model or (entry["name"] if entry else None)
        print(f"[route] {method} {self.path.split('?')[0]} "
              f"model={model!r} -> :{port} ({route_kind})", flush=True)

        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        is_chat = self.path.startswith("/v1/chat/completions")
        with LOCK:
            STATE["requests"] += 1
            STATE["inflight"] += 1
            if is_chat:
                STATE["chat_requests"] += 1

        conn = None
        try:
            conn = http.client.HTTPConnection(UP_HOST, port, timeout=900)
            conn.request(method, self.path, body=body, headers=headers)
            resp = conn.getresponse()

            self.send_response(resp.status)
            for key, val in resp.getheaders():
                low = key.lower()
                if low in HOP or low == "content-length" or low.startswith("x-gateway-"):
                    continue
                self.send_header(key, val)
            self.send_header("X-Gateway-Route", route_kind)
            self.send_header("X-Gateway-Model", str(model or ""))
            self.send_header("X-Gateway-Port", str(port))

            clen = resp.getheader("Content-Length")
            if clen is not None and resp.status not in (204, 304):
                self.send_header("Content-Length", clen)
                self.end_headers()
                while True:
                    chunk = resp.read1(16384)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            else:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read1(16384)
                    if not chunk:
                        break
                    self.wfile.write(b"%X\r\n" % len(chunk) + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            with LOCK:
                STATE["errors"] += 1
            print(f"[route] upstream :{port} failed: {exc!r}", flush=True)
            try:
                self.send_json({"error": f"upstream :{port} unavailable: {exc!r}",
                                "model": model, "route": route_kind}, 502)
            except Exception:  # noqa: BLE001
                pass
        finally:
            with LOCK:
                STATE["inflight"] -= 1
            if conn is not None:
                conn.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    threading.Thread(target=sampler, daemon=True).start()
    reload_stop = threading.Event()
    threading.Thread(target=registry_watcher, args=(reload_stop,), daemon=True).start()
    initial = registry_models()
    print(f"gateway :{PORT} -> {len(initial)} registry model(s), legacy fallback "
          f"{UP_HOST}:{UP_PORT}", flush=True)
    for row in initial:
        print(f"  [model] {row['name']:<26} :{row['port']}  {row['path']}", flush=True)
    Server(("0.0.0.0", PORT), Handler).serve_forever()
