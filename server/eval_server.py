#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_server.py — 独立的 lm-evaluation-harness 评测后端（vLLM 通过 HTTP 调用）

设计目标
--------
* 独立进程，端口 8010（可用 EVAL_PORT 覆盖），不依赖 / 不修改 gateway.py。
* 只用 Python 标准库（http.server + urllib + subprocess）。
* 平台无关：Windows 上也能跑，但本项目在 WSL Ubuntu 里运行；
  lm_eval 子进程默认用 /opt/venv/bin/lm_eval。

接口
----
  GET  /                       -> 评测页面（eval.html 存在时）
  GET  /eval.html              -> 同上
  GET  /study/eval             -> 同上（方便网关直接映射）
  GET  /api/health             -> 健康检查 + 当前运行
  GET  /api/tasks              -> 评测集清单（含官方参考分、few-shot、题量、不可用任务映射）
  GET  /api/models             -> 探测各模型端点（/v1/models）
  POST /api/runs               -> 启动评测，返回 run_id（同一时间只允许 1 个，否则 409）
  GET  /api/runs               -> 历史运行列表
  GET  /api/runs/<id>          -> 单次运行详情（状态/进度/结果/与官方分对比/tail 日志）
  GET  /api/runs/<id>/log      -> 原始日志（?tail=N 只看最后 N 行）
  GET  /api/runs/<id>/samples  -> 逐题样本（?task=&offset=&limit=；native run 读 samples_native.json）
  GET  /api/overview           -> 总览矩阵（模型 × benchmark 的最新 done 分数 + benchmark 元数据/SOTA）
  GET  /api/benchmarks         -> benchmark 说明数据数组（同 overview.benchmarks，供说明弹窗）
  POST /api/runs/<id>/cancel   -> 取消运行

POST /api/runs body
-------------------
  {
    "task": "gsm8k" | ["mmlu", "gsm8k"],   # 必填，lm_eval 任务名（支持数组或逗号串）
    "limit": 10,                            # 可选，题数上限；留空/0 = 全部
    "num_fewshot": 5,                       # 可选，不传则用任务默认
    "batch_size": 4,                        # 可选，映射为 num_concurrent
    "model_base": "http://127.0.0.1:8002/v1",  # 可选，vLLM base url
    "apply_chat_template": true,            # 可选
    "gen_kwargs": "temperature=0,do_sample=false,max_gen_toks=2048",  # 可选
    "model_name": "Qwen3.5-9B",             # 可选，覆盖 /v1/models 探测结果
    "tokenizer": "Qwen/Qwen3.5-9B"          # 可选，覆盖 tokenizer 推断
  }

持久化
------
  eval_runs/<run_id>.json     运行元数据 + 解析后的结果（原子写）
  eval_runs/<run_id>.log      lm_eval 原始 stdout/stderr
  eval_runs/<run_id>/         lm_eval --output_path 输出目录（results_*.json）
  eval_runs/<run_id>/samples_native.json  native runner 逐题样本（上限 500 条/任务）
  benchmarks_meta.json        benchmark 说明 / SOTA 元数据（由 Qwen3.5-9B model card 生成）
"""

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

# --------------------------------------------------------------------------
# 路径 / 常量
# --------------------------------------------------------------------------
SERVER_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SERVER_DIR)      # repo root
DOCS_DIR = os.path.join(BASE_DIR, "docs")
DATA_DIR = os.path.join(BASE_DIR, "data")
RUNS_DIR = os.path.join(DATA_DIR, "eval_runs")
OFFICIAL_PATH = os.path.join(DATA_DIR, "official_scores.json")
BENCHMARKS_META_PATH = os.path.join(DATA_DIR, "benchmarks_meta.json")
PAGE_PATH = os.path.join(DOCS_DIR, "eval.html")

# 逐题样本：每个任务最多记录多少条（防止全量 1.3 万题把 JSON 撑爆）
SAMPLE_RECORD_CAP = 500

HOST = os.environ.get("EVAL_HOST", "127.0.0.1")
PORT = int(os.environ.get("EVAL_PORT", "8010"))

DEFAULT_MODEL_BASE = os.environ.get("EVAL_MODEL_BASE", "http://127.0.0.1:8002/v1")
DEFAULT_GEN_KWARGS = os.environ.get("EVAL_GEN_KWARGS", "temperature=0,max_gen_toks=512")
DEFAULT_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "4"))
REQUEST_TIMEOUT = int(os.environ.get("EVAL_HTTP_TIMEOUT", "1800"))

# 模型端点预设（页面下拉框用）；base_url 是 OpenAI 兼容的 /v1
# 顺序即页面默认优先级：第一个健康的会被自动选中（当前默认组合是 :8002 + :8003）
# tokenizer 一律写**本地路径**：Qwen3.5-0.8B 与 9B 的 tokenizer.json SHA256 相同，
# 用 9B 的仓库名也能跑通，但端口复用时会静默用错模型，故不再依赖仓库名推断。
MODEL_PRESETS = [
    {
        "id": "qwen35-08b-8002",
        "name": "Qwen3.5-0.8B (:8002)",
        "base_url": "http://127.0.0.1:8002/v1",
        "model_name": "qwen3.5-0.8b",
        "tokenizer": "/models/Qwen3.5-0.8B",
        "note": "当前默认小模型：bf16、ctx 4096；与 9B 共用同一 tokenizer，loglik 类任务用本地路径最稳",
    },
    {
        "id": "nemotron-e2b-8003",
        "name": "Nemotron-3.5-Bolt-E2B (:8003)",
        "base_url": "http://127.0.0.1:8003/v1",
        "model_name": "nemotron-3.5-bolt-e2b",
        "tokenizer": "/models/Nemotron-3.5-Bolt-E2B-BF16",
        "note": "Gemma4 架构（GemmaTokenizer）；served name 无法映射回 HF 仓库，tokenizer 必须显式本地路径",
    },
    {
        "id": "qwen35-9b-8001",
        "name": "Qwen3.5-9B (:8001)",
        "base_url": "http://127.0.0.1:8001/v1",
        "model_name": "qwen3.5-9b",
        "tokenizer": "/models/Qwen3.5-9B",
        "note": "当前离线（16GB 卡与两个小模型互斥）；恢复需先停 :8002/:8003，FP8 在线量化、ctx 2048",
    },
]

# 从服务端模型名推断 tokenizer（vLLM 的 served-model-name 常是短名）
TOKENIZER_HINTS = [
    ("qwen3.5-0.8b", "/models/Qwen3.5-0.8B"),
    ("nemotron-3.5", "/models/Nemotron-3.5-Bolt-E2B-BF16"),
    ("qwen3.5-9b", "Qwen/Qwen3.5-9B"),
    ("qwen3.5-4b", "Qwen/Qwen3.5-4B"),
    ("smollm2-135m", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("smollm2-360m", "HuggingFaceTB/SmolLM2-360M-Instruct"),
]

# 主指标优先级（不同任务原表 metric 不同，输出时尽量给一个“主分数”）
METRIC_PRIORITY = [
    "prompt_level_strict_acc",
    "inst_level_strict_acc",
    "exact_match",
    "acc_norm",
    "acc",
    "pass@1",
    "f1",
    "bleu",
    "chrf",
    "em",
]

TQDM_PCT_RE = re.compile(r"(\d{1,3})%\|")
TQDM_FRAC_RE = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\s*\[")
TQDM_ETA_RE = re.compile(r"<([\d:]+),\s*([\d.]+)\s*(?:it/s|s/it)")
RUNNING_RE = re.compile(r"Running\s+([a-zA-Z_]+)\s+requests")
TASK_NAME_RE = re.compile(r"^\s*(?:Task|task)\s*[:=]\s*(\S+)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

# 任务兼容性：
#   chat   —— lm_eval 的 local-chat-completions（chat template 由 vLLM 应用，
#             可注入 chat_template_kwargs.enable_thinking=false）是否支持
#   native —— 内置轻量 runner（直接 /v1/chat/completions + 自写判分）是否支持
# 说明：local-chat-completions 不支持 loglikelihood，所以 multiple_choice 类任务
# （C-Eval / MMLU / HellaSwag / ARC / Winogrande / TruthfulQA / LongBench v2 等）
# 无法走 chat 模式；其中 C-Eval / MMLU 用 native runner 直接生成答案再判分。
DEFAULT_TASK_COMPAT = {"chat": False, "native": False}
TASK_COMPAT = {
    "mmlu_pro": {"chat": True, "native": True},
    "mmlu_redux_generative": {"chat": True, "native": False},
    "ceval-valid": {"chat": False, "native": True},
    "gpqa_diamond_cot_zeroshot": {"chat": True, "native": True},
    "ifeval": {"chat": True, "native": False},
    "longbench2": {"chat": False, "native": False},
    "mmmlu_zh_cn": {"chat": False, "native": False},
    "mmlu_prox_en": {"chat": True, "native": False},
    "include_base_44_chinese": {"chat": False, "native": False},
    "global_piqa_generation": {"chat": True, "native": False},
    "mmlu": {"chat": False, "native": True},
    "gsm8k": {"chat": True, "native": True},
    "hellaswag": {"chat": False, "native": False},
    "arc_challenge": {"chat": False, "native": False},
    "winogrande": {"chat": False, "native": False},
    "truthfulqa_mc2": {"chat": False, "native": False},
    "minerva_math": {"chat": True, "native": False},
}
NATIVE_TASK_KINDS = {
    "mmlu_pro": "mmlu_pro",
    "mmlu": "mmlu",
    "ceval-valid": "ceval",
    "gpqa_diamond_cot_zeroshot": "gpqa",
    "gsm8k": "gsm8k",
}
NATIVE_TASK_METRIC = {
    "mmlu_pro": "exact_match",
    "mmlu": "acc",
    "ceval-valid": "acc",
    "gpqa_diamond_cot_zeroshot": "acc",
    "gsm8k": "exact_match",
}

# lm_eval 同一 metric 可能带多个 filter 变体（如 gsm8k 的 strict-match / flexible-extract），
# 结果 JSON 的 key 形如 "exact_match,flexible-extract"，解析时保留 filter 并优先选下面这些。
FILTER_PREFERENCE = ["flexible-extract", "custom-extract", "strict-match", "default", "none"]

LOCK = threading.RLock()
RUNS = {}            # run_id -> run dict（含内部 _ 前缀字段）
ACTIVE_ID = None     # 当前运行中的 run_id
_LM_EVAL_INFO = {"bin": None, "version": None, "prefix": None, "checked": False}
_PROBE_CACHE = {"ts": 0.0, "data": None}


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_int(v, default=None):
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _safe_bool(v, default=False):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in ("1", "true", "yes", "on", "y")


def norm_base_url(url):
    """归一化 OpenAI 兼容 base url：去掉尾部 /、/completions，补 /v1。"""
    u = (url or "").strip().rstrip("/")
    if not u:
        u = DEFAULT_MODEL_BASE
    if u.endswith("/completions"):
        u = u[: -len("/completions")]
    if not u.endswith("/v1") and "/v1/" not in u:
        u = u.rstrip("/") + "/v1"
    return u


def http_json(url, timeout=3.0):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def probe_models(base_url, timeout=2.0):
    """GET {base}/models，返回 {ok, model_name, max_model_len, error}。"""
    base = norm_base_url(base_url)
    try:
        data = http_json(base + "/models", timeout=timeout)
        items = data.get("data") or []
        first = items[0] if items else {}
        return {
            "ok": True,
            "base_url": base,
            "model_name": first.get("id"),
            "max_model_len": first.get("max_model_len"),
            "models": [it.get("id") for it in items],
            "error": None,
        }
    except Exception as e:  # noqa: BLE001 - 探测失败不致命
        return {"ok": False, "base_url": base, "model_name": None,
                "max_model_len": None, "models": [], "error": f"{type(e).__name__}: {e}"}


def probe_all_presets(force=False):
    """带 3s 缓存地探测所有预设端点。"""
    now = time.time()
    with LOCK:
        if not force and _PROBE_CACHE["data"] is not None and now - _PROBE_CACHE["ts"] < 3:
            return _PROBE_CACHE["data"]
    out = []
    for p in MODEL_PRESETS:
        info = probe_models(p["base_url"])
        out.append({
            "id": p["id"], "name": p["name"], "base_url": norm_base_url(p["base_url"]),
            "model_name": info["model_name"] or p.get("model_name"),
            "tokenizer": p.get("tokenizer"), "note": p.get("note"),
            "ok": info["ok"], "max_model_len": info["max_model_len"],
            "error": info["error"],
        })
    with LOCK:
        _PROBE_CACHE["ts"] = now
        _PROBE_CACHE["data"] = out
    return out


def resolve_tokenizer(base_url, model_name):
    """按 base_url 预设 → 模型名关键词 → HF 仓库名 推断 tokenizer。"""
    base = norm_base_url(base_url)
    for p in MODEL_PRESETS:
        if norm_base_url(p["base_url"]) != base:
            continue
        if not p.get("tokenizer"):
            continue
        # 预设的 served name 与探测结果不一致时（例如端口被复用），不要盲用预设
        if p.get("model_name") is None or p.get("model_name") == model_name:
            return p["tokenizer"]
    low = (model_name or "").lower()
    for key, tok in TOKENIZER_HINTS:
        if key in low:
            return tok
    if model_name and "/" in str(model_name):
        return model_name
    return None


# --------------------------------------------------------------------------
# lm_eval 可执行文件定位
# --------------------------------------------------------------------------
def resolve_lm_eval():
    if _LM_EVAL_INFO["checked"]:
        return _LM_EVAL_INFO
    candidates = [
        os.environ.get("LM_EVAL_BIN"),
        "/opt/venv/bin/lm_eval",
        "/opt/lmvenv/bin/lm_eval",
        os.path.join(os.path.dirname(sys.executable), "lm_eval"),
    ]
    bin_path = None
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            bin_path = c
            break
    if bin_path is None:
        bin_path = shutil.which("lm_eval")
    version = None
    try:
        from importlib.metadata import version as _v  # noqa: PLC0415

        version = _v("lm-eval")
    except Exception:  # noqa: BLE001
        try:
            from importlib.metadata import version as _v  # noqa: PLC0415

            version = _v("lm_eval")
        except Exception:  # noqa: BLE001
            version = None
    prefix = []  # 0.4.13 起 CLI 是 `lm_eval run ...`，旧版没有子命令
    if bin_path:
        try:
            help_out = subprocess.run(
                [bin_path, "--help"], capture_output=True, text=True, timeout=30
            ).stdout
            if "Available commands" in help_out and re.search(r"^\s+run\b", help_out, re.M):
                prefix = ["run"]
        except Exception:  # noqa: BLE001
            prefix = []
    _LM_EVAL_INFO.update({"bin": bin_path, "version": version,
                          "prefix": prefix, "checked": True})
    return _LM_EVAL_INFO


def lm_eval_ready():
    info = resolve_lm_eval()
    return bool(info.get("bin"))


# --------------------------------------------------------------------------
# official_scores.json / 任务目录
# --------------------------------------------------------------------------
def load_official():
    try:
        with open(OFFICIAL_PATH, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        doc = {"model": "unknown", "tasks": [], "scores": {},
               "notes": ["official_scores.json 缺失"], "lm_eval_tasks": [],
               "unavailable": []}
    tasks = doc.get("lm_eval_tasks") or []
    catalog = {t["id"]: t for t in tasks if t.get("id")}
    return doc, tasks, catalog


OFFICIAL_DOC, CATALOG_TASKS, CATALOG = load_official()


# ---- 按模型区分的官方分（official_scores_extra.json，由部署 agent 从各模型卡解析） ----
def _norm_name(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _load_extra_official():
    path = os.path.join(DATA_DIR, "official_scores_extra.json")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


OFFICIAL_EXTRA = _load_extra_official()


def official_overrides_for_model(model_name):
    """按 run 的模型名匹配 official_scores_extra.json。

    返回 `{归一化任务名: (原名, 分数或 None, 来源模型名)}`；
    **返回 None 表示该模型没有专属 model card**（例如 9B 本体，它的官方分就在 catalog 里），
    此时调用方才应回退到 `catalog.official_score`。返回值里的 None 分数表示"card 明确写了未发布"。
    """
    key = _norm_name(model_name)
    if not key or not OFFICIAL_EXTRA:
        return None
    best = None
    for name, scores in OFFICIAL_EXTRA.items():
        if name.startswith("_") or not isinstance(scores, dict):
            continue
        n = _norm_name(name)
        if not n:
            continue
        if n == key:
            best = (name, scores)
            break
        if best is None and (key in n or n in key):
            best = (name, scores)
    if not best:
        return None
    name, scores = best
    out = {}
    for k, v in scores.items():
        if isinstance(v, (int, float)):
            out[_norm_name(k)] = (k, float(v), name)
        elif v is None:
            # 模型卡明确写了 null（该模型未发布此项）→ 记录“有该任务但无官方分”，
            # 避免回退成默认模型（Qwen3.5-9B）的分数。
            out[_norm_name(k)] = (k, None, name)
    return out


def _official_for(task, cat, overrides):
    """返回 (官方分, 来源说明)。

    - `overrides is None`：该模型没有专属 card → 用 catalog 里的 9B 官方分；
    - 该模型有 card：**严格按 card 判定**，card 没列的任务返回 (None, None)，
      绝不回退成 Qwen3.5-9B 的官方分（否则会算出无意义的 delta）。
    """
    if overrides is not None:
        ot = cat.get("official_task") or task
        hit = overrides.get(_norm_name(ot))
        if hit is not None:
            return hit[1], hit[2]
        return None, None
    score = cat.get("official_score")
    if isinstance(score, (int, float)):
        return float(score), OFFICIAL_DOC.get("model")
    return None, None



def catalog_for_task(task_id):
    """给 lm_eval 任务名找 catalog 项（支持 group 前缀匹配）。"""
    if task_id in CATALOG:
        return CATALOG[task_id]
    for tid, t in CATALOG.items():
        if task_id.startswith(tid + "_") or tid.startswith(task_id + "_"):
            return t
    return None


def get_defaults():
    return {
        "model_base": DEFAULT_MODEL_BASE,
        "limit": None,
        "num_fewshot": None,
        "batch_size": DEFAULT_BATCH_SIZE,
        "apply_chat_template": True,
        "thinking": False,
        "gen_kwargs": DEFAULT_GEN_KWARGS,
    }


# --------------------------------------------------------------------------
# 进度解析
# --------------------------------------------------------------------------
def _parse_eta(text):
    parts = [int(p) for p in text.split(":") if p.strip().isdigit()]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 1:
        return parts[0]
    return None


class ProgressTracker:
    """从 lm_eval / tqdm 的 stdout 粗略解析进度；解析失败按时间估算。"""

    def __init__(self, tasks, expected_seconds):
        self.tasks = list(tasks)
        self.n = max(1, len(self.tasks))
        self.phase = 0
        self.pct = 0.0
        self.done = None
        self.total = None
        self.eta_s = None
        self.source = "wait"      # tqdm | estimate
        self.last_tqdm = 0.0
        self.expected_seconds = max(20.0, float(expected_seconds))
        self.started = time.time()
        self.current_task = self.tasks[0] if self.tasks else None
        self._pct_seen = 0.0

    def feed(self, line):
        now = time.time()
        m = RUNNING_RE.search(line)
        if m:
            self.phase = min(self.phase + 1, self.n)
            self.pct = 0.0
            self.done = None
            self.total = None
            self.source = "tqdm"
            self.current_task = self.tasks[min(self.phase - 1, self.n - 1)]
            return
        if "%|" not in line and "it/s" not in line and "s/it" not in line:
            return
        fm = TQDM_FRAC_RE.search(line)
        pm = TQDM_PCT_RE.search(line)
        if fm:
            try:
                self.done = int(fm.group(1))
                self.total = max(1, int(fm.group(2)))
                self.pct = min(1.0, self.done / self.total)
            except (TypeError, ValueError):
                pass
        elif pm:
            try:
                self.pct = min(1.0, int(pm.group(1)) / 100.0)
            except (TypeError, ValueError):
                pass
        em = TQDM_ETA_RE.search(line)
        if em:
            self.eta_s = _parse_eta(em.group(1))
        self.last_tqdm = now
        self.source = "tqdm"
        if self.pct >= self._pct_seen:
            self._pct_seen = self.pct

    def overall(self):
        phase_done = max(0, self.phase - 1)
        if self.source == "tqdm":
            return min(0.995, (phase_done + self.pct) / self.n)
        # 完全没有 tqdm 输出时，按时间线性估算（封顶 90%，避免假完成）
        elapsed = max(0.0, time.time() - self.started)
        if elapsed < 10:
            return 0.01
        return min(0.90, max(0.02, elapsed / self.expected_seconds))

    def snapshot(self):
        elapsed = max(0.0, time.time() - self.started)
        lay = self.overall()
        # 估算值可能超过 tqdm 值；取较大者但保持单调
        pct = max(lay, min(0.995, (max(0, self.phase - 1) + self.pct) / self.n) if self.source == "tqdm" else 0.0)
        if self.source != "tqdm" and time.time() - self.last_tqdm > 20:
            pct = max(pct, min(0.90, elapsed / self.expected_seconds))
        return {
            "percent": round(min(99.5, max(0.0, pct * 100.0)), 1),
            "phase": f"{max(1, self.phase)}/{self.n}",
            "current_task": self.current_task,
            "done": self.done,
            "total": self.total,
            "eta_seconds": self.eta_s,
            "elapsed_seconds": round(elapsed, 1),
            "source": self.source if self.source == "tqdm" else "estimate",
        }


def estimate_seconds(tasks, limit):
    """按任务类型/题量粗略估计总耗时，仅用于进度兜底。"""
    total = 0.0
    for tid in tasks:
        cat = catalog_for_task(tid) or {}
        size = cat.get("size") or 1000
        n = min(size, limit) if limit else size
        metric = cat.get("metric") or ""
        # 选择题/loglikelihood 主要受并发影响，生成式（exact_match/CoT）更慢
        per = 0.35 if metric in ("acc", "acc_norm") else 2.2
        total += max(1, n) * per
    return max(30.0, total)


# --------------------------------------------------------------------------
# 运行持久化
# --------------------------------------------------------------------------
def run_file(run_id):
    return os.path.join(RUNS_DIR, run_id + ".json")


def log_file(run_id):
    return os.path.join(RUNS_DIR, run_id + ".log")


def run_dir(run_id):
    return os.path.join(RUNS_DIR, run_id)


def _strip_internal(run):
    out = {}
    for k, v in run.items():
        if k.startswith("_"):
            continue
        if k == "tail":
            continue
        out[k] = v
    return out


def save_run(run):
    os.makedirs(RUNS_DIR, exist_ok=True)
    rec = _strip_internal(run)
    rec["_saved_at"] = now_iso()
    path = run_file(run["id"])
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)


def load_history():
    os.makedirs(RUNS_DIR, exist_ok=True)
    for fn in os.listdir(RUNS_DIR):
        if not fn.endswith(".json"):
            continue
        rid = fn[:-5]
        if "/" in rid or "\\" in rid:
            continue
        path = os.path.join(RUNS_DIR, fn)
        try:
            with open(path, "r", encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(rec, dict) or not rec.get("id"):
            continue
        if rec.get("status") == "running":
            rec["status"] = "error"
            rec["error"] = "服务重启，运行被中断"
            rec["finished_at"] = rec.get("finished_at") or rec.get("started_at")
        rec["_tail"] = deque(maxlen=400)
        rec["_tracker"] = None
        if rec.get("progress", {}).get("percent") == 100:
            rec["progress"]["percent"] = 100.0
        RUNS[rec["id"]] = rec
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(_strip_internal(rec), f, ensure_ascii=False, indent=1, default=str)
        except Exception:  # noqa: BLE001
            pass


def _refresh_official_rows(rec):
    """读取时按当前口径重算 official_score / official_source / delta（不改分数本身）。

    历史 run 落盘时对 0.8B / Nemotron 可能沿用了 9B 的官方分；这里在读取路径上纠正，
    保持 `data/eval_runs/*.json` 作为不可变的审计记录（与 EVAL_RESULTS.md 的约定一致）。
    """
    model_name = (rec.get("model") or {}).get("model_name")
    overrides = official_overrides_for_model(model_name)
    for key in ("comparison", "result_rows"):
        rows = rec.get(key)
        if not isinstance(rows, list):
            continue
        fixed = []
        for row in rows:
            if not isinstance(row, dict):
                fixed.append(row)
                continue
            row = dict(row)
            cat = catalog_for_task(row.get("task")) or {}
            official, source = _official_for(row.get("task"), cat, overrides)
            row["official_score"] = official
            row["official_source"] = source
            score = row.get("score")
            row["delta"] = (round(score - float(official), 2)
                            if official is not None and score is not None else None)
            fixed.append(row)
        rec[key] = fixed
    return rec


def public_run(run, tail_n=200, include_tail=True):
    out = _refresh_official_rows(_strip_internal(run))
    out["log_url"] = f"/api/runs/{run['id']}/log"
    if include_tail:
        out["tail"] = list(run.get("_tail") or [])[-tail_n:]
    return out


def summary_run(run):
    comp = run.get("comparison") or []
    score_txt = " · ".join(
        f"{c.get('name') or c.get('task')} {c.get('score')}%" for c in comp if c.get("score") is not None
    )
    return {
        "id": run.get("id"),
        "status": run.get("status"),
        "created_at": run.get("created_at"),
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"),
        "duration_s": run.get("duration_s"),
        "tasks": run.get("params", {}).get("task"),
        "limit": run.get("params", {}).get("limit"),
        "num_fewshot": run.get("params", {}).get("num_fewshot"),
        "model_name": run.get("model", {}).get("model_name"),
        "model_base": run.get("model", {}).get("base_url"),
        "progress": run.get("progress"),
        "score_summary": score_txt,
        "error": run.get("error"),
    }


# --------------------------------------------------------------------------
# lm_eval 结果解析
# --------------------------------------------------------------------------
def find_results_file(rdir):
    if not os.path.isdir(rdir):
        return None
    found = []
    for root, _dirs, files in os.walk(rdir):
        for fn in files:
            if fn.startswith("results_") and fn.endswith(".json"):
                found.append(os.path.join(root, fn))
    if not found:
        return None
    return max(found, key=os.path.getmtime)


def _pick_metric(metrics, preferred=None):
    if preferred and preferred in metrics:
        return preferred
    for m in METRIC_PRIORITY:
        if m in metrics:
            return m
    for m, v in metrics.items():
        if isinstance(v, (int, float)) and not m.endswith("_stderr"):
            return m
    return None


def _collect_metrics(entry):
    """把 lm_eval 结果条目转成 [(metric, filter, value)]。"""
    out = []
    for mk, mv in entry.items():
        if isinstance(mv, bool) or not isinstance(mv, (int, float)):
            continue
        if "," not in mk:
            continue
        metric, filt = mk.split(",", 1)
        out.append((metric, filt, float(mv)))
    return out


def _choose_metric(rows, preferred):
    """按任务指定 metric → 通用优先级 → filter 偏好，选一个主指标。"""
    metrics = [r for r in rows if not r[0].endswith("_stderr")]
    cand = [r for r in metrics if r[0] == preferred] if preferred else []
    if not cand:
        for m in METRIC_PRIORITY:
            cand = [r for r in metrics if r[0] == m]
            if cand:
                break
    if not cand:
        cand = metrics
    if not cand:
        return None

    def rank(r):
        try:
            return FILTER_PREFERENCE.index(r[1])
        except ValueError:
            return len(FILTER_PREFERENCE)

    cand = sorted(cand, key=rank)
    return cand[0]


def parse_lm_results(path, tasks, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = data.get("results") or {}
    n_samples = data.get("n-samples") or {}
    configs = data.get("configs") or {}

    def match_key(task):
        if task in results:
            return task
        for k in results:
            if k == task or k.startswith(task + "_") or k.startswith(task + "-"):
                return k
        return None

    rows = []
    for task in tasks:
        key = match_key(task)
        cat = catalog_for_task(task) or {}
        official, official_source = _official_for(task, cat, overrides)
        if key is None:
            rows.append({
                "task": task, "name": cat.get("name") or task,
                "metric": None, "score": None, "matched": False,
                "official_task": cat.get("official_task"),
                "official_score": official,
                "official_source": official_source,
                "delta": None, "samples": None,
                "category": cat.get("category"),
                "comparability": cat.get("comparability") or "unknown",
            })
            continue
        entry = results.get(key) or {}
        metric_rows = _collect_metrics(entry)
        chosen = _choose_metric(metric_rows, cat.get("metric"))
        metric, metric_filter, score = None, None, None
        if chosen is not None:
            metric, metric_filter, raw = chosen
            score = round(raw * 100.0, 2)
        ns = n_samples.get(key) or {}
        samples = None
        if isinstance(ns, dict):
            samples = ns.get("effective", ns.get("original"))
        delta = None
        if official is not None and score is not None:
            delta = round(score - float(official), 2)
        all_metrics = {}
        for m, filt, raw in metric_rows:
            label = m if filt in ("none", "") else f"{m}[{filt}]"
            all_metrics[label] = round(raw * 100.0, 2)
        rows.append({
            "task": task, "name": cat.get("name") or task,
            "metric": metric, "metric_filter": metric_filter,
            "score": score, "matched": True,
            "official_task": cat.get("official_task"),
            "official_score": official,
            "official_source": official_source,
            "delta": delta,
            "samples": samples,
            "category": cat.get("category"),
            "comparability": cat.get("comparability") or "unknown",
            "all_metrics": all_metrics,
            "fewshot": (configs.get(key) or {}).get("num_fewshot"),
        })
    # 保留精简的原始 results（仅指标）
    slim = {}
    for key, entry in results.items():
        slim[key] = {
            mk: mv for mk, mv in entry.items()
            if isinstance(mv, (int, float)) and "," in mk
        }
    return rows, slim, data.get("n-samples")


def json_comp_rows(rows):
    """结果行转页面用的精简结构。"""
    return [
        {
            "task": r.get("task"), "name": r.get("name"),
            "metric": r.get("metric"), "metric_filter": r.get("metric_filter"),
            "score": r.get("score"),
            "official_task": r.get("official_task"), "official_score": r.get("official_score"),
            "official_source": r.get("official_source"),
            "delta": r.get("delta"), "samples": r.get("samples"),
            "category": r.get("category"), "comparability": r.get("comparability"),
            "matched": r.get("matched"),
        }
        for r in rows
    ]


# --------------------------------------------------------------------------
# 总览矩阵 / benchmark 元数据 / 逐题样本
# --------------------------------------------------------------------------
_MODEL_DISPLAY = {
    "qwen3.5-0.8b": "Qwen3.5-0.8B",
    "qwen3.5-4b": "Qwen3.5-4B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "nemotron-3.5-bolt-e2b": "Nemotron-3.5-Bolt-E2B",
}

# benchmark 类别显示顺序（总览矩阵列顺序）
_CATEGORY_ORDER = [
    "Knowledge & STEM",
    "Instruction Following",
    "Long Context",
    "Reasoning & Coding",
    "General Agent",
    "Multilingualism",
    "Classic",
    "Other",
]


def display_model_name(name):
    """服务端模型名 → 展示名：qwen3.5-0.8b → Qwen3.5-0.8B。"""
    raw = str(name or "").strip()
    if not raw:
        return "Unknown"
    low = raw.lower()
    if low in _MODEL_DISPLAY:
        return _MODEL_DISPLAY[low]
    for k, v in _MODEL_DISPLAY.items():
        if _norm_name(k) == _norm_name(low):
            return v
    # 通用美化：按 -/_ 切词，qwen→Qwen、3.5 保留、0.8b→0.8B、e2b→E2B
    parts = []
    for p in re.split(r"[-_\s]+", raw):
        if not p:
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?b", p, re.I):
            parts.append(p[:-1] + "B")
        elif re.fullmatch(r"[a-z]\d+b", p, re.I):
            parts.append(p.upper())
        else:
            parts.append(p[0].upper() + p[1:])
    return "-".join(parts) or raw


def load_run_records():
    """从 eval_runs/*.json 读取全部历史 run 元数据（跳过子目录、临时文件、损坏文件）。"""
    out = []
    try:
        names = os.listdir(RUNS_DIR)
    except OSError:
        return out
    for fn in names:
        # 只认 <run_id>.json；save_run 的临时文件是 <run_id>.json.tmp，天然跳过
        if not fn.endswith(".json"):
            continue
        rid = fn[:-5]
        if not re.fullmatch(r"[A-Za-z0-9_]+", rid):
            continue
        path = os.path.join(RUNS_DIR, fn)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        rec.setdefault("id", rid)
        out.append(rec)
    return out


def _run_when(rec):
    """run 的排序/展示时间：created_at 优先（字符串 ISO 可直接比较）。"""
    return str(rec.get("created_at") or rec.get("finished_at") or rec.get("id") or "")


# ---- benchmarks_meta.json（带 mtime 缓存，改文件无需重启） ----
_BENCH_META_CACHE = {"mtime": None, "doc": None}


def benchmarks_meta():
    try:
        mtime = os.path.getmtime(BENCHMARKS_META_PATH)
    except OSError:
        return {"tasks": {}}
    cached = _BENCH_META_CACHE
    if cached["doc"] is not None and cached["mtime"] == mtime:
        return cached["doc"]
    try:
        with open(BENCHMARKS_META_PATH, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {"tasks": {}}
    if not isinstance(doc, dict):
        doc = {"tasks": {}}
    if not isinstance(doc.get("tasks"), dict):
        doc["tasks"] = {}
    cached["mtime"] = mtime
    cached["doc"] = doc
    return doc


def _extra_scores_for_model(model_name):
    """返回 (model card 里的模型名, 官方分 dict) 或 None；保留 null（未发布）语义。"""
    key = _norm_name(model_name)
    if not key or not OFFICIAL_EXTRA:
        return None
    best = None
    for name, scores in OFFICIAL_EXTRA.items():
        if name.startswith("_") or not isinstance(scores, dict):
            continue
        n = _norm_name(name)
        if not n:
            continue
        if n == key:
            return name, scores
        if best is None and (key in n or n in key):
            best = (name, scores)
    return best


def official_for_overview(model_name, task):
    """overview 用的官方分（按模型区分）。

    - 该模型有专属 card：只认 card —— card 显式 null 或**压根没列该任务**都返回 (None, ...)，
      不回退到 9B 默认分（否则矩阵里的 delta 会错配成"对 9B 官方分"）；
    - 该模型没有 card（9B 本体）：回退到 catalog 里的 9B 官方分。

    返回 (官方分或 None, 来源模型名)。
    """
    cat = catalog_for_task(task) or {}
    official_task = cat.get("official_task") or task
    hit = _extra_scores_for_model(model_name)
    if hit:
        card_name, scores = hit
        for k, v in scores.items():
            if _norm_name(k) != _norm_name(official_task):
                continue
            if isinstance(v, (int, float)):
                return float(v), card_name
            return None, card_name
        return None, None
    score = cat.get("official_score")
    if isinstance(score, (int, float)):
        return float(score), OFFICIAL_DOC.get("model")
    return None, None


def benchmark_entry(task):
    """单个 benchmark 的说明结构（benchmarks_meta.json 优先，缺失则回退任务目录）。"""
    meta = benchmarks_meta()
    cat = catalog_for_task(task) or {}
    tmeta = (meta.get("tasks") or {}).get(task) or {}
    if not tmeta:
        # task 名可能是 lm_eval 子任务（如 mmlu_pro_xxx），用归一化/前缀再找一次
        for k, v in (meta.get("tasks") or {}).items():
            if isinstance(v, dict) and (_norm_name(k) == _norm_name(task)
                                        or str(task).startswith(k + "_")):
                tmeta = v
                break

    name = tmeta.get("name") or cat.get("name") or task
    category = tmeta.get("category") or cat.get("category") or "Other"
    metric = (tmeta.get("metric") or cat.get("metric")
              or NATIVE_TASK_METRIC.get(task))
    size = tmeta.get("size", cat.get("size"))
    fewshot = tmeta.get("fewshot", cat.get("fewshot"))
    description = tmeta.get("description") or cat.get("desc") or ""

    sota = None
    if isinstance(tmeta.get("sota_score"), (int, float)):
        sota = {
            "model": tmeta.get("sota_model") or "unknown",
            "score": float(tmeta["sota_score"]),
            "source": tmeta.get("sota_source") or meta.get("source"),
        }

    official9b = tmeta.get("official_qwen9b")
    if not isinstance(official9b, (int, float)):
        official9b = cat.get("official_score")
    if not isinstance(official9b, (int, float)):
        official9b = None

    if not description:
        description = (f"{name} 评测任务，指标 {metric or 'acc'}"
                       f"，{int(size) if isinstance(size, (int, float)) else '?'} 题"
                       f"，官方默认 {fewshot if fewshot is not None else '?'}-shot。")
        if sota is None:
            description += "官方表未收录该 benchmark。"

    return {
        "task": task,
        "name": name,
        "category": category,
        "description": description,
        "metric": metric,
        "size": size,
        "fewshot": fewshot,
        "sota": sota,
        "official_qwen9b": official9b,
    }


def _sort_benchmarks(entries):
    catalog_order = {t.get("id"): i for i, t in enumerate(CATALOG_TASKS)}
    cat_rank = {c: i for i, c in enumerate(_CATEGORY_ORDER)}
    entries.sort(key=lambda e: (
        cat_rank.get(e.get("category"), len(_CATEGORY_ORDER)),
        catalog_order.get(e.get("task"), 10 ** 6),
        str(e.get("task")),
    ))
    return entries


def done_run_tasks():
    """所有 status=done 的 run 里出现过的任务（按首次出现顺序）。"""
    seen, tasks = set(), []
    for rec in sorted(load_run_records(), key=_run_when):
        if str(rec.get("status")) != "done":
            continue
        for row in (rec.get("comparison") or rec.get("result_rows") or []):
            t = row.get("task") if isinstance(row, dict) else None
            if t and t not in seen:
                seen.add(t)
                tasks.append(t)
    return tasks


def build_benchmarks(include_all=False):
    """返回 benchmark 说明数组；默认只含“有模型跑过”的任务，?all=1 时含全部任务目录。"""
    meta = benchmarks_meta()
    if include_all:
        ids = list((meta.get("tasks") or {}).keys())
        if not ids:
            ids = [t.get("id") for t in CATALOG_TASKS if t.get("id")]
    else:
        ids = done_run_tasks()
    return _sort_benchmarks([benchmark_entry(t) for t in ids if t])


def build_overview():
    """总览矩阵数据：每个模型 × 每个 benchmark 取最新一次 status=done 的分数。"""
    records = [r for r in load_run_records() if str(r.get("status")) == "done"]
    records.sort(key=lambda r: (_run_when(r), str(r.get("id") or "")))

    models = {}
    task_union = []
    seen_tasks = set()
    for rec in records:
        model_name = (rec.get("model") or {}).get("model_name")
        if not model_name:
            continue
        model_name = str(model_name)
        m = models.get(model_name)
        if m is None:
            m = models[model_name] = {
                "name": model_name,
                "display": display_model_name(model_name),
                "last_run_at": None,
                "run_count": 0,
                "_scores": {},
            }
        m["run_count"] += 1
        when = _run_when(rec)
        if when and (not m["last_run_at"] or when > str(m["last_run_at"])):
            m["last_run_at"] = when

        for row in (rec.get("comparison") or rec.get("result_rows") or []):
            if not isinstance(row, dict):
                continue
            task = row.get("task")
            if not task:
                continue
            if task not in seen_tasks:
                seen_tasks.add(task)
                task_union.append(task)
            score = row.get("score")
            official, official_source = official_for_overview(model_name, task)
            delta = None
            if isinstance(score, (int, float)) and isinstance(official, (int, float)):
                delta = round(float(score) - float(official), 2)
            # records 已按时间升序，后写入即最新
            m["_scores"][task] = {
                "score": float(score) if isinstance(score, (int, float)) else None,
                "samples": row.get("samples"),
                "official": official,
                "official_source": official_source,
                "delta": delta,
                "run_id": rec.get("id"),
                "duration_s": rec.get("duration_s"),
                "status": "done",
                "metric": row.get("metric"),
                "run_at": rec.get("created_at") or rec.get("finished_at"),
            }

    model_list = []
    for m in models.values():
        m["scores"] = m.pop("_scores")
        model_list.append(m)
    # 最近跑过的模型排前面
    model_list.sort(key=lambda x: (x.get("last_run_at") or ""), reverse=True)

    return {
        "generated_at": round(time.time(), 3),
        "models": model_list,
        "benchmarks": _sort_benchmarks([benchmark_entry(t) for t in task_union]),
    }


# ---- 逐题样本（native runner 写 samples_native.json） ----
def samples_file(run_id):
    return os.path.join(run_dir(run_id), "samples_native.json")


def write_native_samples(run_id, samples_by_task):
    """原子写 samples_native.json：{"run_id":..., "tasks": {<task>: {"items": [...], "total": N}}}"""
    if not samples_by_task:
        return None
    path = samples_file(run_id)
    doc = {
        "run_id": run_id,
        "generated_at": now_iso(),
        "tasks": samples_by_task,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, default=str)
    os.replace(tmp, path)
    return path


def _load_samples_doc(run_id):
    try:
        with open(samples_file(run_id), "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _samples_for_task(doc, task):
    """兼容多种存储形态：{"tasks": {<task>: {...}}} / {<task>: {...}} / {"task": {...}}。"""
    if not isinstance(doc, dict):
        return None
    entries = doc.get("tasks")
    if isinstance(entries, dict):
        entry = entries.get(task)
        if isinstance(entry, dict):
            return entry
        for k, v in entries.items():
            if _norm_name(k) == _norm_name(task) and isinstance(v, dict):
                return v
    entry = doc.get(task)
    if isinstance(entry, dict) and isinstance(entry.get("items"), list):
        return entry
    entry = doc.get("task")
    if isinstance(entry, dict) and isinstance(entry.get("items"), list):
        return entry
    if isinstance(doc.get("items"), list):
        return doc
    return None


def run_samples_payload(run_id, task=None, offset=0, limit=200):
    """GET /api/runs/<id>/samples 的载荷。返回 (payload, None) 或 (None, (code, detail))。"""
    run = RUNS.get(run_id)
    if run is None:
        return None, (404, "run 不存在")
    params = run.get("params") or {}
    run_tasks = params.get("task") or []
    if isinstance(run_tasks, str):
        run_tasks = [run_tasks]
    task = str(task or "").strip()
    if not task:
        task = run_tasks[0] if run_tasks else ""
    if not task:
        return None, (400, "缺少 task 参数")

    payload = {"run_id": run_id, "task": task}
    runner = str(params.get("runner") or "")
    if runner != "native":
        payload.update({
            "available": False,
            "reason": "lm_eval 运行未记录逐题样本，仅提供聚合指标",
            "total": 0, "items": [],
        })
        return payload, None

    doc = _load_samples_doc(run_id)
    if doc is None:
        payload.update({
            "available": False,
            "reason": "该 native run 未记录逐题样本（旧版本 runner）",
            "total": 0, "items": [],
        })
        return payload, None

    entry = _samples_for_task(doc, task)
    if entry is None:
        payload.update({
            "available": False,
            "reason": "该 run 没有此任务的逐题样本",
            "total": 0, "items": [],
        })
        return payload, None

    items = entry.get("items") or []
    if not isinstance(items, list):
        items = []
    total = entry.get("total")
    if not isinstance(total, int):
        total = len(items)
    try:
        offset = max(0, int(offset or 0))
    except (TypeError, ValueError):
        offset = 0
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 200
    limit = max(1, min(500, limit))
    chunk = items[offset:offset + limit]
    payload.update({
        "available": True,
        "total": total,
        "recorded": len(items),
        "offset": offset,
        "limit": limit,
        "returned": len(chunk),
        "items": chunk,
    })
    return payload, None


# --------------------------------------------------------------------------
# 运行核心
# --------------------------------------------------------------------------
def _run_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + os.urandom(2).hex()


def _handle_log_line(run, line):
    line = ANSI_RE.sub("", line.rstrip("\r\n"))
    if not line:
        return
    if len(line) > 2000:
        line = line[:2000] + " …[truncated]"
    run["_log_fh"].write(line + "\n")
    run["_log_fh"].flush()
    dq = run.get("_tail")
    if dq is not None:
        dq.append(line)
    tracker = run.get("_tracker")
    if tracker is not None:
        tracker.feed(line)
        run["progress"] = tracker.snapshot()
    # 每 3s 落一次盘（进度），避免进程崩溃丢状态
    now = time.time()
    if now - run.get("_last_persist", 0) >= 3:
        run["_last_persist"] = now
        try:
            save_run(run)
        except Exception:  # noqa: BLE001
            pass


def _reader_loop(run, proc):
    buf = ""
    try:
        while True:
            chunk = proc.stdout.read(4096)
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            buf += text
            parts = re.split(r"\r\n|\r|\n", buf)
            buf = parts.pop() if parts else ""
            for ln in parts:
                try:
                    _handle_log_line(run, ln)
                except Exception:  # noqa: BLE001
                    pass
            if len(buf) > 20000:  # 超长无换行输出，强制切
                try:
                    _handle_log_line(run, buf)
                except Exception:  # noqa: BLE001
                    pass
                buf = ""
        if buf:
            _handle_log_line(run, buf)
    except Exception:  # noqa: BLE001
        pass


def _finalize(run_id, exit_code):
    global ACTIVE_ID
    run = RUNS.get(run_id)
    if run is None:
        return
    run["finished_at"] = now_iso()
    started = run.get("_started_ts") or time.time()
    run["duration_s"] = round(max(0.0, time.time() - started), 1)
    run["exit_code"] = exit_code
    try:
        run["_log_fh"].close()
    except Exception:  # noqa: BLE001
        pass

    if run.get("cancel_requested"):
        run["status"] = "cancelled"
        run["error"] = "已取消（用户请求）"
        run["progress"] = dict(run.get("progress") or {}, percent=(
            run.get("progress") or {}).get("percent", 0.0))
    elif exit_code == 0:
        run["status"] = "done"
        run["error"] = None
        run["progress"] = dict(run.get("progress") or {}, percent=100.0,
                               phase=f"{len(run.get('params', {}).get('task') or [])}/{len(run.get('params', {}).get('task') or [])}",
                               source="done")
        out_json = find_results_file(run_dir(run_id))
        run["output_json"] = os.path.relpath(out_json, BASE_DIR) if out_json else None
        if out_json:
            try:
                rows, slim, ns = parse_lm_results(
                    out_json, run["params"]["task"],
                    official_overrides_for_model((run.get("model") or {}).get("model_name")))
                run["result"] = {"results": slim, "n_samples": ns, "path": run["output_json"]}
                run["comparison"] = json_comp_rows(rows)
                run["result_rows"] = rows
            except Exception as e:  # noqa: BLE001
                run["status"] = "error"
                run["error"] = f"结果解析失败: {type(e).__name__}: {e}"
        else:
            run["status"] = "error"
            run["error"] = "lm_eval 正常退出但没找到 results_*.json（检查 --output_path）"
    else:
        run["status"] = "error"
        tail = list(run.get("_tail") or [])[-25:]
        run["error"] = "运行失败（exit_code=%s）\n%s" % (exit_code, "\n".join(tail))

    with LOCK:
        if ACTIVE_ID == run_id:
            ACTIVE_ID = None
    try:
        save_run(run)
    except Exception:  # noqa: BLE001
        pass


def _supervise(run_id):
    run = RUNS.get(run_id)
    proc = run.get("_proc") if run else None
    if proc is None:
        return
    try:
        _reader_loop(run, proc)
    finally:
        try:
            exit_code = proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            exit_code = -9
        _finalize(run_id, exit_code)


def _kill_proc(run_id, sig=signal.SIGTERM):
    run = RUNS.get(run_id)
    proc = (run or {}).get("_proc")
    if proc is None or proc.poll() is not None:
        return False
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), sig)
        else:
            proc.kill() if sig == signal.SIGKILL else proc.terminate()
    except Exception:  # noqa: BLE001
        try:
            proc.kill() if sig == signal.SIGKILL else proc.terminate()
        except Exception:  # noqa: BLE001
            return False
    return True


def split_top_level_commas(s):
    """按顶层逗号切分（忽略 [] {} () 与引号内的逗号）。"""
    parts, buf = [], []
    depth = 0
    quote = None
    for ch in s or "":
        if quote is not None:
            buf.append(ch)
            if ch == quote and (len(buf) < 2 or buf[-2] != "\\"):
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            buf.append(ch)
            continue
        if ch in "[{(":
            depth += 1
            buf.append(ch)
            continue
        if ch in "]})":
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    last = "".join(buf).strip()
    if last:
        parts.append(last)
    return [p for p in parts if p]


def _gen_kwargs_tokens(gen_kwargs_str, mode, thinking, max_len):
    """
    拆分 gen_kwargs 并注入/钳制：
      * chat 模式追加 chat_template_kwargs={"enable_thinking": false}（vLLM 扩展字段）
      * 小上下文（如 2304）时把 max_gen_toks 压到 max_len/4，避免 prompt+gen 超限
    """
    items = split_top_level_commas(gen_kwargs_str or "")
    keys = {it.split("=", 1)[0].strip() for it in items if "=" in it}
    gen_key, gen_val = None, None
    for it in items:
        if "=" not in it:
            continue
        k, v = it.split("=", 1)
        if k.strip() in ("max_gen_toks", "max_tokens"):
            gen_key = k.strip()
            try:
                gen_val = int(float(v))
            except (TypeError, ValueError):
                gen_val = None
    if gen_val is None:
        gen_key = "max_gen_toks"
        gen_val = 512 if mode == "lm_eval_chat" else 256
        items.append(f"{gen_key}={gen_val}")
    if max_len and max_len <= 8192:
        cap = max(64, int(max_len * 0.25))
        if gen_val > cap:
            for i, it in enumerate(items):
                if it.split("=", 1)[0].strip() in ("max_gen_toks", "max_tokens"):
                    items[i] = f"{it.split('=', 1)[0].strip()}={cap}"
            gen_val = cap
    if mode == "lm_eval_chat" and "chat_template_kwargs" not in keys:
        items.append('chat_template_kwargs={"enable_thinking": %s}'
                     % ("True" if thinking else "False"))
    return items


def _task_compat(task):
    return TASK_COMPAT.get(task, DEFAULT_TASK_COMPAT)


def choose_runner(tasks, apply_chat_template, runner="auto"):
    """决定用哪种 runner：lm_eval_chat / lm_eval_completions / native。"""
    if runner == "native":
        bad = [t for t in tasks if not _task_compat(t)["native"]]
        if bad:
            return None, ("native runner 不支持这些任务: " + ", ".join(bad)
                          + "（支持: " + ", ".join(sorted(NATIVE_TASK_KINDS)) + "）")
        return "native", ""
    if runner in ("lm_eval_chat", "lm_eval_completions"):
        if runner == "lm_eval_chat" or apply_chat_template:
            bad = [t for t in tasks if not _task_compat(t)["chat"]]
            if bad:
                return None, ("local-chat-completions 不支持这些任务（需要 loglikelihood）: "
                              + ", ".join(bad) + "；可改用 native runner，或关闭 apply chat template")
            return "lm_eval_chat", ""
        return "lm_eval_completions", ""
    # auto
    if apply_chat_template:
        if all(_task_compat(t)["chat"] for t in tasks):
            return "lm_eval_chat", ""
        if all(_task_compat(t)["native"] for t in tasks):
            return "native", ""
        bad = [t for t in tasks if not (_task_compat(t)["chat"] or _task_compat(t)["native"])]
        return None, ("chat 模式下这些任务没有可用 runner: " + ", ".join(bad)
                      + "；请取消勾选，或关闭 apply chat template（走 completions/loglikelihood）")
    return "lm_eval_completions", ""


def _build_command(run_id, params, model_info):
    info = resolve_lm_eval()
    if not info.get("bin"):
        raise RuntimeError("找不到 lm_eval 可执行文件（可用 LM_EVAL_BIN 指定）")
    mode = params.get("runner") or "lm_eval_chat"
    base = model_info["base_url"]
    model_name = model_info["model_name"]
    tokenizer = model_info.get("tokenizer")
    max_len = int(model_info.get("max_model_len") or 8192)
    batch = int(params.get("batch_size") or DEFAULT_BATCH_SIZE)
    thinking = bool(params.get("thinking"))

    if mode == "lm_eval_chat":
        # chat template 由 vLLM 应用；chat_template_kwargs 通过 gen_kwargs 注入
        model_args = [
            "model=" + str(model_name),
            "base_url=" + base + "/chat/completions",
            "tokenizer_backend=None",
            "num_concurrent=" + str(max(1, batch)),
            "max_length=" + str(max(512, max_len)),
            "timeout=" + str(REQUEST_TIMEOUT),
        ]
        model_type = "local-chat-completions"
        use_chat_flag = True
    else:
        model_args = [
            "model=" + str(model_name),
            "base_url=" + base + "/completions",
            "num_concurrent=" + str(max(1, batch)),
            "max_length=" + str(max(512, max_len)),
            "timeout=" + str(REQUEST_TIMEOUT),
        ]
        if tokenizer:
            model_args += ["tokenizer=" + tokenizer, "tokenizer_backend=huggingface"]
        model_type = "local-completions"
        use_chat_flag = bool(params.get("apply_chat_template"))

    cmd = [info["bin"]] + list(info.get("prefix") or []) + [
        "--model", model_type,
        "--model_args", ",".join(model_args),
        "--tasks", *params["task"],
        "--output_path", run_dir(run_id),
    ]
    if params.get("limit"):
        cmd += ["--limit", str(params["limit"])]
    if params.get("num_fewshot") is not None:
        cmd += ["--num_fewshot", str(params["num_fewshot"])]
    gen_tokens = _gen_kwargs_tokens(params.get("gen_kwargs") or "", mode, thinking, max_len)
    if gen_tokens:
        cmd += ["--gen_kwargs", *gen_tokens]
    if use_chat_flag:
        cmd += ["--apply_chat_template"]
    return cmd, {
        "base_url": base,
        "model_name": model_name,
        "tokenizer": tokenizer,
        "max_model_len": max_len,
    }


# --------------------------------------------------------------------------
# 轻量 native runner：直接调 /v1/chat/completions + 自写判分
#   local-chat-completions 无法跑 multiple_choice / loglikelihood 类任务
#   （C-Eval、MMLU 等），这里用「让模型直接输出答案 + 抽取/比对」的方式补上。
#   进度直接写入 run["progress"]，日志与持久化完全复用 lm_eval 路径。
# --------------------------------------------------------------------------
class _RunCancelled(Exception):
    pass


def _native_log(run, msg):
    _handle_log_line(run, "[native] " + str(msg))


def _native_chat_complete(base, model, prompt, max_tokens, thinking, timeout=300,
                          return_meta=False):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0,
        "top_p": 1.0,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                base.rstrip("/") + "/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("响应没有 choices")
            content = choices[0].get("message", {}).get("content") or ""
            if not return_meta:
                return content
            usage = data.get("usage") or {}
            return content, {
                "usage": usage if isinstance(usage, dict) else {},
                "finish_reason": choices[0].get("finish_reason"),
            }
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chat/completions 调用失败: {type(last_err).__name__}: {last_err}")


def _sample_limit(samples, limit):
    if not limit or limit >= len(samples):
        return samples
    import random  # noqa: PLC0415

    idx = list(range(len(samples)))
    random.Random(1234).shuffle(idx)
    keep = sorted(idx[: int(limit)])
    return [samples[i] for i in keep]


def _load_native_samples(kind, limit, run):
    from datasets import load_dataset  # noqa: PLC0415 - 仅 native 模式需要

    samples = []
    if kind == "mmlu_pro":
        _native_log(run, "加载数据集 TIGER-Lab/MMLU-Pro (test) …")
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        for ex in ds:
            opts = [str(o) for o in (ex.get("options") or []) if str(o).strip()]
            ans = str(ex.get("answer", "")).strip().upper()
            if len(opts) < 2 or len(ans) != 1 or ans not in "ABCDEFGHIJ":
                continue
            samples.append({"question": str(ex.get("question", "")), "choices": opts, "answer": ans})
    elif kind == "mmlu":
        _native_log(run, "加载数据集 cais/mmlu (test) …")
        ds = load_dataset("cais/mmlu", "all", split="test")
        for ex in ds:
            choices = [str(c) for c in (ex.get("choices") or [])]
            try:
                ans = "ABCD"[int(ex.get("answer", -1))]
            except (TypeError, ValueError, IndexError):
                continue
            if len(choices) != 4:
                continue
            samples.append({"question": str(ex.get("question", "")), "choices": choices, "answer": ans})
    elif kind == "ceval":
        _native_log(run, "加载数据集 ceval/ceval-exam（52 学科，val split，首次较慢；hf-mirror 有 429 限流）…")
        from datasets import get_dataset_config_names  # noqa: PLC0415

        names = get_dataset_config_names("ceval/ceval-exam")
        # limit 冒烟时没必要下全部 52 个学科（每个 config 一次 HF 请求，容易触发限流）
        target = int(limit) * 3 if limit else None
        for i, name in enumerate(names):
            try:
                ds = load_dataset("ceval/ceval-exam", name, split="val")
            except Exception as e:  # noqa: BLE001
                _native_log(run, f"  跳过 {name}: {type(e).__name__}: {e}")
                continue
            for ex in ds:
                ans = str(ex.get("answer", "")).strip().upper()
                choices = [str(ex.get(k, "")).strip() for k in ("A", "B", "C", "D")]
                if ans not in ("A", "B", "C", "D") or not all(choices):
                    continue
                samples.append({"question": str(ex.get("question", "")), "choices": choices,
                                "answer": ans, "subject": name})
            if (i + 1) % 5 == 0:
                _native_log(run, f"  已加载 {i + 1}/{len(names)} 学科，{len(samples)} 题")
            if target and len(samples) >= target and i >= 2:
                _native_log(run, f"  limit 模式：仅加载前 {i + 1} 个学科做抽样（结果不具代表性）")
                break
    elif kind == "gpqa":
        _native_log(run, "加载数据集 Idavidrein/gpqa (gpqa_diamond, gated?) …")
        import random  # noqa: PLC0415

        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train",
                          trust_remote_code=True)
        rng = random.Random(1234)
        for idx, ex in enumerate(ds):
            correct = str(ex.get("Correct Answer", "")).strip()
            incorrect = [str(ex.get(f"Incorrect Answer {i}", "")).strip() for i in (1, 2, 3)]
            if not correct or not all(incorrect):
                continue
            choices = [correct] + incorrect
            order = list(range(4))
            rng.shuffle(order)
            choices = [choices[j] for j in order]
            ans = "ABCD"[order.index(0)]
            samples.append({"question": str(ex.get("Question", "")), "choices": choices, "answer": ans})
    elif kind == "gsm8k":
        _native_log(run, "加载数据集 openai/gsm8k (test) …")
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for ex in ds:
            ans_text = str(ex.get("answer", ""))
            gold = ans_text.split("####")[-1].strip()
            if not gold:
                continue
            samples.append({"question": str(ex.get("question", "")), "answer": gold,
                            "answer_text": ans_text})
    else:
        raise RuntimeError(f"未知 native 任务类型: {kind}")
    return _sample_limit(samples, limit)


def _native_prompt(task, sample):
    letters = "ABCDEFGHIJ"
    if task == "gsm8k":
        return ("Solve the following math problem. Output only the final numeric answer, "
                "with no explanation.\n\nQuestion: " + sample["question"] + "\nAnswer:")
    lines = ["Answer the following multiple-choice question.",
             "Reply with ONLY the letter of the correct option (for example: C). Do not explain.",
             "", "Question: " + sample["question"], ""]
    for i, c in enumerate(sample["choices"]):
        lines.append(f"{letters[i]}. {c}")
    lines += ["", "Answer:"]
    return "\n".join(lines)


def _extract_choice(text, n_choices):
    letters = "ABCDEFGHIJ"[: max(1, n_choices)]
    t = (text or "").strip()
    if not t:
        return None
    # 思考模式下只解析 </think> 之后的最终回答（前面推理里的字母是噪声）
    if "</think>" in t:
        tail = t.rsplit("</think>", 1)[-1].strip()
        if tail:
            t = tail
    m = re.search(r'"answer"\s*:\s*"([A-J])"', t)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper()
    m = re.search(r"[《「]?答案[》」]?\s*[是为:：]?\s*[\(\"\'\s]*([A-J])\b", t)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper()
    m = re.search(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*[\(\"\'\s]*([A-J])\b", t, re.I)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper()
    m = re.match(r"\s*[\(\"\'\s]*([A-J])[\)\"\'\.]?\s*$", t, re.I)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper()
    m = re.match(r"\s*[\(\"\'\s]*([A-J])\b", t, re.I)
    if m and m.group(1).upper() in letters:
        return m.group(1).upper()
    # 兜底：取最后一个独立字母（“先分析 A/B/C，最后选 C” 这类）
    all_letters = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", t)
    if all_letters and all_letters[-1].upper() in letters:
        return all_letters[-1].upper()
    return None


def _extract_number(text):
    t = (text or "").replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return nums[-1] if nums else None


def _numbers_equal(pred, gold):
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(str(gold).replace(",", ""))) < 1e-4
    except (TypeError, ValueError):
        return str(pred).strip() == str(gold).strip()


def _grade_native(task, sample, text):
    if task == "gsm8k":
        pred = _extract_number(text)
        return _numbers_equal(pred, sample["answer"]), pred
    pred = _extract_choice(text, len(sample["choices"]))
    return (pred == sample["answer"]), pred


def _native_worker(run_id):
    run = RUNS.get(run_id)
    if run is None:
        return
    tasks = list(run["params"]["task"])
    limit = run["params"].get("limit")
    thinking = bool(run["params"].get("thinking"))
    max_len = int(run["model"].get("max_model_len") or 4096)
    max_tokens = max(16, min(256, int(max_len * 0.06)))
    # 思考模式必须有足够输出预算，否则 reasoning 被截断、答案根本没生成。
    # 优先用 gen_kwargs 里的 max_gen_toks；否则按上下文留出 prompt 空间。
    _gk = run["params"].get("gen_kwargs") or ""
    _m = re.search(r"max_gen_toks\s*=\s*(\d+)", _gk)
    if thinking:
        budget = int(_m.group(1)) if _m else max(512, max_len - 700)
        max_tokens = max(64, min(budget, max(256, max_len - 400)))
    base = run["model"]["base_url"]
    model = run["model"]["model_name"]
    timeout = int(os.environ.get("EVAL_NATIVE_TIMEOUT", "120"))
    exp = run["_tracker"].expected_seconds if run.get("_tracker") else None
    try:
        loaded = {}
        run["progress"] = {
            "percent": 0.0, "source": "native-loading", "phase": f"0/{len(tasks)}",
            "current_task": tasks[0] if tasks else None, "done": None, "total": None,
            "elapsed_seconds": 0.0, "eta_seconds": None,
        }
        for ti, t in enumerate(tasks):
            if run.get("cancel_requested"):
                raise _RunCancelled()
            run["progress"] = {
                "percent": 0.0, "source": "native-loading", "phase": f"{ti + 1}/{len(tasks)}",
                "current_task": t, "done": None, "total": None,
                "elapsed_seconds": round(time.time() - run["_started_ts"], 1), "eta_seconds": None,
            }
            loaded[t] = _load_native_samples(NATIVE_TASK_KINDS[t], limit, run)
            if not loaded[t]:
                raise RuntimeError(f"任务 {t} 没加载到样本（数据集 gated/版本变化？）")
            _native_log(run, f"{t}: {len(loaded[t])} 题（limit={limit if limit else '全量'}）")
        total = sum(len(v) for v in loaded.values())
        done = 0
        results, n_samples = {}, {}
        all_samples = {}   # task -> {"items": [...], "total": N}
        run["_native_total"] = total
        for ti, t in enumerate(tasks):
            rows = loaded[t]
            correct, shown = 0, []
            task_items = []   # 逐题样本（最多 SAMPLE_RECORD_CAP 条）
            for i, sample in enumerate(rows):
                if run.get("cancel_requested"):
                    raise _RunCancelled()
                prompt = _native_prompt(t, sample)
                t0 = time.time()
                text, meta = _native_chat_complete(
                    base, model, prompt, max_tokens, thinking, timeout,
                    return_meta=True)
                latency_s = time.time() - t0
                ok, pred = _grade_native(t, sample, text)
                correct += 1 if ok else 0
                done += 1
                if len(shown) < 6:
                    shown.append({"gold": sample["answer"], "pred": pred,
                                  "out": re.sub(r"\s+", " ", text)[:160]})
                if len(task_items) < SAMPLE_RECORD_CAP:
                    usage = (meta or {}).get("usage") or {}
                    comp_tok = usage.get("completion_tokens")
                    tot_tok = usage.get("total_tokens")
                    tokens = (comp_tok if isinstance(comp_tok, int)
                              else (tot_tok if isinstance(tot_tok, int) else None))
                    task_items.append({
                        "idx": i,
                        "question": str(sample.get("question") or "")[:400],
                        "choices": [str(c)[:200] for c in (sample.get("choices") or [])],
                        "gold": sample["answer"],
                        "pred": pred,
                        "correct": bool(ok),
                        "output": (text or "")[:600],
                        "latency_s": round(latency_s, 3),
                        "tokens": tokens,
                    })
                run["progress"] = {
                    "percent": round(done / max(1, total) * 100.0, 1),
                    "phase": f"{ti + 1}/{len(tasks)}",
                    "current_task": t,
                    "done": i + 1,
                    "total": len(rows),
                    "elapsed_seconds": round(time.time() - run["_started_ts"], 1),
                    "source": "native",
                    "eta_seconds": None,
                }
                if i < 6 or (i + 1) % 20 == 0 or (i + 1) == len(rows):
                    _native_log(run, f"{t} {i + 1}/{len(rows)} gold={sample['answer']} "
                                     f"pred={pred} {'✓' if ok else '✗'} acc={correct / (i + 1):.3f}")
            acc = correct / max(1, len(rows))
            metric = NATIVE_TASK_METRIC[t]
            stderr = math.sqrt(acc * (1 - acc) / len(rows)) if rows else 0.0
            results[t] = {
                "name": t, "alias": t,
                f"{metric},native": acc,
                f"{metric}_stderr,native": stderr,
                "sample_len": len(rows),
            }
            n_samples[t] = {"original": len(rows), "effective": len(rows)}
            run["_native_samples"] = shown
            all_samples[t] = {"items": task_items, "total": len(rows)}
            try:
                p = write_native_samples(run_id, all_samples)
                if p:
                    _native_log(run, f"{t}: 逐题样本 {len(task_items)}/{len(rows)} 条 → "
                                     f"{os.path.relpath(p, BASE_DIR)}")
            except Exception as e:  # noqa: BLE001 - 样本落盘失败不影响评测结果
                _native_log(run, f"警告: 逐题样本写入失败 {type(e).__name__}: {e}")
            _native_log(run, f"{t} 完成: {metric}={acc * 100:.2f}% ({correct}/{len(rows)})")
        out = os.path.join(run_dir(run_id), "results_native.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"results": results, "n-samples": n_samples,
                       "configs": {t: {"num_fewshot": 0, "runner": "native"} for t in tasks}},
                      f, ensure_ascii=False, indent=1)
        _finalize(run_id, 0)
    except _RunCancelled:
        _native_log(run, "收到取消请求，已停止")
        _finalize(run_id, -2)
    except Exception as e:  # noqa: BLE001
        _native_log(run, "失败: %s: %s" % (type(e).__name__, e))
        _native_log(run, traceback.format_exc()[-2000:])
        _finalize(run_id, 1)


def _supervise_native(run_id):
    _native_worker(run_id)


def start_run(body):
    """校验参数、启动评测（lm_eval 子进程或 native 线程），返回 (run_public, None) 或 (None, (code, detail))。"""
    global ACTIVE_ID

    # ---- 参数解析 ----
    raw_task = body.get("task")
    if isinstance(raw_task, (list, tuple)):
        tasks = [str(t).strip() for t in raw_task if str(t).strip()]
    elif raw_task:
        tasks = [t.strip() for t in str(raw_task).split(",") if t.strip()]
    else:
        tasks = []
    if not tasks:
        return None, (400, "缺少参数 task（lm_eval 任务名，如 gsm8k / mmlu）")
    if len(tasks) > 16:
        return None, (400, "一次最多 16 个任务")
    for t in tasks:
        if not re.fullmatch(r"[A-Za-z0-9_.:/-]+", t):
            return None, (400, f"非法任务名: {t!r}")

    limit = body.get("limit")
    if limit in (None, "", 0, "0"):
        limit = None
    else:
        try:
            limit = float(limit)
            if limit < 0:
                raise ValueError
            limit = int(limit) if limit >= 1 else limit
        except (TypeError, ValueError):
            return None, (400, "limit 需为数字或留空")

    num_fewshot = _safe_int(body.get("num_fewshot"), None)
    if num_fewshot is not None and (num_fewshot < 0 or num_fewshot > 64):
        return None, (400, "num_fewshot 需在 0~64 之间")
    batch_size = _safe_int(body.get("batch_size"), DEFAULT_BATCH_SIZE) or DEFAULT_BATCH_SIZE
    if batch_size < 1 or batch_size > 128:
        return None, (400, "batch_size 需在 1~128 之间")
    apply_chat_template = _safe_bool(body.get("apply_chat_template"), True)
    thinking = _safe_bool(body.get("thinking"), False)
    runner_req = str(body.get("runner") or "auto").strip().lower()
    if runner_req not in ("auto", "lm_eval_chat", "lm_eval_completions", "native"):
        return None, (400, "runner 只能是 auto / lm_eval_chat / lm_eval_completions / native")
    gen_kwargs = str(body.get("gen_kwargs") or "").strip()
    if len(gen_kwargs) > 500:
        return None, (400, "gen_kwargs 过长")

    base = norm_base_url(str(body.get("model_base") or DEFAULT_MODEL_BASE))
    model_name = (body.get("model_name") or "").strip() or None
    tokenizer = (body.get("tokenizer") or "").strip() or None

    # ---- 并发限制（GPU 独占） ----
    with LOCK:
        if ACTIVE_ID and RUNS.get(ACTIVE_ID, {}).get("status") == "running":
            return None, (409, f"已有评测在运行（run_id={ACTIVE_ID}），同一时间只允许 1 个任务")

    # ---- 探测模型端点 ----
    probe = probe_models(base)
    if not model_name:
        if probe.get("ok") and probe.get("model_name"):
            model_name = probe["model_name"]
        else:
            return None, (502, f"无法连接模型端点 {base}/models：{probe.get('error')}；"
                               "可用 model_name 参数显式指定服务端模型名")
    max_len = int(probe.get("max_model_len") or 8192)

    # ---- 选择 runner ----
    mode, mode_err = choose_runner(tasks, apply_chat_template, runner_req)
    if mode is None:
        return None, (400, mode_err)
    if mode.startswith("lm_eval") and not lm_eval_ready():
        return None, (503, "lm_eval 未安装或不可执行；请先在 /opt/venv 安装 lm-eval（或改用 native runner）")
    if mode == "native" and num_fewshot:
        return None, (400, "native runner 仅支持 0-shot（上下文 2304 也放不下 few-shot）")

    # 小上下文保护：chat/native 默认降 0-shot，否则 few-shot 直接超 max_model_len
    warnings = []
    if mode != "lm_eval_completions":
        if num_fewshot is None:
            num_fewshot = 0
            if max_len <= 8192:
                warnings.append(f"max_model_len={max_len}，自动使用 0-shot（few-shot 会挤爆上下文）")
        elif num_fewshot > 0 and max_len <= 4096:
            warnings.append(f"max_model_len={max_len} 很小，{num_fewshot}-shot 很可能超上下文")
        if thinking and max_len <= 8192:
            warnings.append(f"thinking=on 且 max_model_len={max_len}：reasoning 会被截断，强烈建议 thinking=off")
        if mode == "native":
            warnings.append("native runner：直接让模型输出答案（非 CoT），0-shot；thinking 由 chat_template_kwargs 控制")
    else:
        if thinking:
            warnings.append("completions 模式无法注入 chat_template_kwargs，thinking 开关不生效")
        if not tokenizer:
            tokenizer = resolve_tokenizer(base, model_name)
        if not tokenizer:
            return None, (400, "无法推断 tokenizer：请传 tokenizer=<HF 仓库名>（如 HuggingFaceTB/SmolLM2-135M-Instruct）")
    if mode != "lm_eval_completions" and not tokenizer:
        tokenizer = resolve_tokenizer(base, model_name)

    run_id = _run_id()
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(run_dir(run_id), exist_ok=True)
    params = {
        "task": tasks,
        "limit": limit,
        "num_fewshot": num_fewshot,
        "batch_size": batch_size,
        "apply_chat_template": apply_chat_template,
        "thinking": thinking,
        "runner": mode,
        "gen_kwargs": gen_kwargs,
        "model_base": base,
        "warnings": warnings,
        "temperature_note": "默认贪心 temperature=0；thinking 通过 chat_template_kwargs.enable_thinking 控制",
    }
    model_info = {
        "base_url": base,
        "model_name": model_name,
        "tokenizer": tokenizer,
        "max_model_len": max_len,
    }
    lf = open(log_file(run_id), "w", encoding="utf-8", errors="replace")
    run = {
        "id": run_id,
        "status": "running",
        "created_at": now_iso(),
        "started_at": now_iso(),
        "finished_at": None,
        "duration_s": None,
        "params": params,
        "model": model_info,
        "command": None,
        "progress": {"percent": 0.0, "source": "wait", "elapsed_seconds": 0.0},
        "result": None,
        "comparison": [],
        "result_rows": [],
        "error": None,
        "cancel_requested": False,
        "output_json": None,
        "_started_ts": time.time(),
        "_last_persist": 0.0,
        "_log_fh": lf,
        "_tail": deque(maxlen=400),
        "_tracker": None if mode == "native" else ProgressTracker(tasks, estimate_seconds(tasks, limit)),
        "_proc": None,
    }

    # ---------- native runner（线程内直接 HTTP 调用） ----------
    if mode == "native":
        with LOCK:
            RUNS[run_id] = run
            ACTIVE_ID = run_id
        _handle_log_line(run, f"[eval_server] {now_iso()} 启动 native run {run_id}")
        _handle_log_line(run, f"[eval_server] base={base} model={model_name} thinking={thinking} "
                               f"max_model_len={max_len}")
        for w in warnings:
            _handle_log_line(run, "[warn] " + w)
        try:
            save_run(run)
        except Exception:  # noqa: BLE001
            pass
        threading.Thread(target=_supervise_native, args=(run_id,), daemon=True).start()
        return public_run(run), None

    # ---------- lm_eval 子进程 ----------
    try:
        cmd, model_info2 = _build_command(run_id, params, model_info)
        model_info = model_info2
    except RuntimeError as e:
        lf.close()
        return None, (503, str(e))
    run["command"] = cmd
    run["model"] = model_info

    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env.setdefault("NLTK_DATA", "/root/nltk_data")
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=env,
            cwd=BASE_DIR,
            start_new_session=True,
        )
    except Exception as e:  # noqa: BLE001
        lf.close()
        return None, (500, f"启动 lm_eval 失败: {type(e).__name__}: {e}")
    run["_proc"] = proc

    with LOCK:
        RUNS[run_id] = run
        ACTIVE_ID = run_id
    _handle_log_line(run, f"[eval_server] {now_iso()} 启动 run {run_id} (runner={mode})")
    _handle_log_line(run, "[eval_server] command: " + " ".join(cmd))
    for w in warnings:
        _handle_log_line(run, "[warn] " + w)
    try:
        save_run(run)
    except Exception:  # noqa: BLE001
        pass
    threading.Thread(target=_supervise, args=(run_id,), daemon=True).start()
    return public_run(run), None


def cancel_run(run_id):
    run = RUNS.get(run_id)
    if run is None:
        return None, (404, "run 不存在")
    if run.get("status") != "running":
        return None, (409, f"run 状态为 {run.get('status')}，无法取消")
    run["cancel_requested"] = True
    _handle_log_line(run, "[eval_server] 收到取消请求，发送 SIGTERM")
    _kill_proc(run_id, signal.SIGTERM)
    # 8 秒后仍未退出则强杀
    def _force():
        if run.get("status") == "running":
            _kill_proc(run_id, getattr(signal, "SIGKILL", signal.SIGTERM))
    t = threading.Timer(8.0, _force)
    t.daemon = True
    t.start()
    return {"ok": True, "id": run_id, "status": "cancelling"}, None


# --------------------------------------------------------------------------
# 日志读取
# --------------------------------------------------------------------------
def read_log_tail(run_id, tail_lines=0):
    path = log_file(run_id)
    if not os.path.isfile(path):
        return None
    try:
        size = os.path.getsize(path)
        limit_bytes = 512 * 1024
        with open(path, "rb") as f:
            if size > limit_bytes:
                f.seek(size - limit_bytes)
                raw = f.read()
                prefix = "…[日志过长，仅显示末尾 512KB]…\n"
            else:
                raw = f.read()
                prefix = ""
        text = prefix + raw.decode("utf-8", "replace")
        if tail_lines and tail_lines > 0:
            lines = text.splitlines()
            text = "\n".join(lines[-tail_lines:])
        return text
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# HTTP 服务
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "vllm-eval-server/1.0"
    protocol_version = "HTTP/1.1"

    # ---------- 基础输出 ----------
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Max-Age", "86400")

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _text(self, text, code=200, ctype="text/plain; charset=utf-8"):
        body = text.encode("utf-8", "replace") if isinstance(text, str) else text
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > 1024 * 1024:
            raise ValueError("body too large")
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        return json.loads(raw.decode("utf-8", "replace"))

    def log_message(self, fmt, *args):  # 避免刷屏
        if os.environ.get("EVAL_VERBOSE"):
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    # ---------- 路由 ----------
    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path in ("/", "/eval.html", "/study/eval"):
                return self._serve_page()
            if path == "/api/health":
                return self._json(self._health())
            if path == "/api/tasks":
                return self._json(self._tasks_payload())
            if path == "/api/models":
                return self._json({"models": probe_all_presets(force=True)})
            if path == "/api/overview":
                return self._json(build_overview())
            if path == "/api/benchmarks":
                qs = parse_qs(parsed.query)
                include_all = _safe_bool((qs.get("all") or [None])[0], False)
                return self._json(build_benchmarks(include_all=include_all))
            if path == "/api/runs":
                return self._json(self._runs_list())
            m = re.fullmatch(r"/api/runs/([A-Za-z0-9_]+)/samples", path)
            if m:
                qs = parse_qs(parsed.query)
                task = (qs.get("task") or [None])[0]
                offset = _safe_int((qs.get("offset") or [None])[0], 0) or 0
                limit = _safe_int((qs.get("limit") or [None])[0], 200)
                payload, err = run_samples_payload(m.group(1), task, offset, limit)
                if err:
                    return self._json({"detail": err[1]}, err[0])
                return self._json(payload)
            m = re.fullmatch(r"/api/runs/([A-Za-z0-9_]+)", path)
            if m:
                return self._run_detail(m.group(1))
            m = re.fullmatch(r"/api/runs/([A-Za-z0-9_]+)/log", path)
            if m:
                qs = parse_qs(parsed.query)
                tail = _safe_int((qs.get("tail") or [None])[0], 0) or 0
                text = read_log_tail(m.group(1), tail)
                if text is None:
                    return self._json({"detail": "run 不存在或没有日志"}, 404)
                return self._text(text)
            return self._json({"detail": "not found", "path": path}, 404)
        except Exception as e:  # noqa: BLE001
            return self._json({"detail": f"internal error: {type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        try:
            if path == "/api/runs":
                try:
                    body = self._read_json_body()
                except Exception as e:  # noqa: BLE001
                    return self._json({"detail": f"JSON 解析失败: {e}"}, 400)
                run, err = start_run(body)
                if err:
                    return self._json({"detail": err[1]}, err[0])
                return self._json(run, 202)
            m = re.fullmatch(r"/api/runs/([A-Za-z0-9_]+)/cancel", path)
            if m:
                res, err = cancel_run(m.group(1))
                if err:
                    return self._json({"detail": err[1]}, err[0])
                return self._json(res)
            return self._json({"detail": "not found", "path": path}, 404)
        except Exception as e:  # noqa: BLE001
            return self._json({"detail": f"internal error: {type(e).__name__}: {e}"}, 500)

    # ---------- 具体处理 ----------
    def _serve_page(self):
        if not os.path.isfile(PAGE_PATH):
            return self._text("eval.html 不存在", 404)
        with open(PAGE_PATH, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _health(self):
        info = resolve_lm_eval()
        with LOCK:
            active = public_run(RUNS[ACTIVE_ID], include_tail=False) if ACTIVE_ID in RUNS else None
            runs = len(RUNS)
        return {
            "ok": True,
            "time": now_iso(),
            "lm_eval": {"bin": info.get("bin"), "version": info.get("version"),
                        "available": bool(info.get("bin")), "cli_prefix": info.get("prefix")},
            "active": active,
            "runs": runs,
            "runs_dir": RUNS_DIR,
        }

    def _tasks_payload(self):
        info = resolve_lm_eval()
        presets = probe_all_presets()
        tasks = []
        for t in CATALOG_TASKS:
            item = dict(t)
            compat = _task_compat(t.get("id"))
            item["chat_compatible"] = bool(compat.get("chat"))
            item["native_supported"] = bool(compat.get("native"))
            item["runner_hint"] = (
                "lm_eval chat" if compat.get("chat")
                else ("native（内置生成+判分）" if compat.get("native")
                      else "仅 completions（loglikelihood，需关 chat template）")
            )
            tasks.append(item)
        return {
            "model": OFFICIAL_DOC.get("model"),
            "source": OFFICIAL_DOC.get("source"),
            "source_mirror": OFFICIAL_DOC.get("source_mirror"),
            "retrieved_at": OFFICIAL_DOC.get("retrieved_at"),
            "protocol": OFFICIAL_DOC.get("protocol"),
            "notes": OFFICIAL_DOC.get("notes"),
            "categories": OFFICIAL_DOC.get("categories"),
            "tasks": tasks,
            "unavailable": OFFICIAL_DOC.get("unavailable") or [],
            "official_scores": OFFICIAL_DOC.get("scores") or {},
            "presets": presets,
            "defaults": get_defaults(),
            "lm_eval": {"bin": info.get("bin"), "version": info.get("version"),
                        "available": bool(info.get("bin"))},
        }

    def _runs_list(self):
        with LOCK:
            items = [summary_run(r) for r in RUNS.values()]
            active = ACTIVE_ID
        items.sort(key=lambda x: x.get("created_at") or "", reverse=True)
        return {"runs": items, "active": active}

    def _run_detail(self, run_id):
        with LOCK:
            run = RUNS.get(run_id)
            if run is None:
                return self._json({"detail": "run 不存在"}, 404)
            qs = parse_qs(urlparse(self.path).query)
            tail_n = _safe_int((qs.get("tail") or [None])[0], 200) or 200
            data = public_run(run, tail_n=min(1000, max(0, tail_n)))
        return self._json(data)


def main():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.makedirs(RUNS_DIR, exist_ok=True)
    load_history()
    info = resolve_lm_eval()
    print("=" * 66)
    print("vllm eval server")
    print("  url       : http://%s:%d/  (页面: /study/eval)" % (HOST, PORT))
    print("  lm_eval   : %s (version=%s)" % (info.get("bin"), info.get("version")))
    print("  runs dir  : %s" % RUNS_DIR)
    print("  page      : %s (%s)" % (PAGE_PATH, "found" if os.path.isfile(PAGE_PATH) else "MISSING"))
    print("  official  : %s (%d tasks in catalog)" % (OFFICIAL_PATH, len(CATALOG_TASKS)))
    print("=" * 66)
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
