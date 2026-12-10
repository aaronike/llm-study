#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""kvcache_probe.py -- 复现"KV Cache 占用率看起来永远是 0"的实验脚本

背景
----
vLLM 的 `vllm:kv_cache_usage_perc` 是一个**瞬时** gauge：
    已分配的 KV block 数 / KV block 池总块数
它既不是"命中率"，也不是"累计缓存量"。SmolLM2-135M 每 token 的 KV 只有
~22.5 KiB，所以几十 token 的短请求只占池子的千分之一级别，
四舍五入就是 0.0%。本脚本用真实请求 + 高频采样把这件事跑出来。

它做四组实验（全部打到 :8003 实验实例，绝不碰 :8001 正式实例）：
  calibration  单条 ~4000 token 请求，校验 kv% 的分子/分母
  baseline     8 个短请求（~128 prompt token / 128 output token），模拟 /study 默认压测
  long         3 条 ~6500 token 长 prompt 的并发批次（每条前缀唯一，避免 prefix cache
               共享 block）：并发 = 容量上限 / 8 / 16，观察 kv% 平台与排队
  prefix       同一长 prompt 连发两次（第二次应命中）vs 两条互不相同 prompt，
               记录 prefix_cache_queries_total / prefix_cache_hits_total 的增量

输出
----
--out 指定的 JSON（默认脚本同目录 kvcache_data.json），包含：
  meta                实例参数、cache_config_info、推导出的 KV 体积
  scenarios.calibration / baseline / long_context / prefix（含原始时间序列）
  idle_after          全部请求结束后的空闲快照（kv 应回落到 0）

用法
----
  /opt/venv/bin/python3 kvcache_probe.py --port 8003 --out kvcache_data.json
可选： --scenario all|calibration|baseline|long|prefix   --interval 0.1

依赖：仅标准库。运行位置：WSL Ubuntu 内（能访问 127.0.0.1:8003），
      脚本放在 /mnt/c/.../wsl-setup 下也能直接跑。
"""
import argparse
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# ---------------------------------------------------------------------------
# 常量：SmolLM2-135M-Instruct 的结构（来自 config.json / vLLM 启动日志）
# ---------------------------------------------------------------------------
N_LAYERS = 30          # num_hidden_layers
N_KV_HEADS = 3         # num_key_value_heads (GQA: 9 Q / 3 KV)
HEAD_DIM = 64          # hidden_size / num_attention_heads = 576 / 9
BYTES_PER_ELEM = 2     # bf16

# 每 token 的 KV 体积 = 2(K,V) * layers * kv_heads * head_dim * 2 bytes
BYTES_PER_TOKEN = 2 * N_LAYERS * N_KV_HEADS * HEAD_DIM * BYTES_PER_ELEM  # 23040 B = 22.5 KiB

FILLER = (
    "The quick brown fox jumps over the lazy dog while the early morning sun "
    "rises slowly over the quiet village and the river keeps flowing through "
    "green fields towards the distant hills where birds sing in the trees. "
)


# ---------------------------------------------------------------------------
# HTTP helpers（只依赖标准库，避免在精简 venv 里装 requests）
# ---------------------------------------------------------------------------
def http_get(url, timeout=10):
    req = urllib.request.Request(url, headers={"Accept": "text/plain"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def http_post_json(url, payload, timeout=600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


# ---------------------------------------------------------------------------
# Prometheus 文本解析：只关心 vllm:* 指标
# ---------------------------------------------------------------------------
LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9eE+.\-]+)$")


def parse_metrics(text):
    """返回 ({name: float 累加值}, {name: {label_dict}})。同名多标签直接相加。"""
    values, labels = {}, {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        name, label_blob, raw = m.group(1), m.group(2), m.group(3)
        try:
            val = float(raw)
        except ValueError:
            continue
        values[name] = values.get(name, 0.0) + val
        if label_blob:
            lab = dict(re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"', label_blob))
            labels.setdefault(name, {}).update(lab)
    return values, labels


def read_metrics(port):
    """一次 /metrics 抓取，返回需要的瞬时值 + 累计 counter（不重复携带 labels）。"""
    text = http_get(f"http://127.0.0.1:{port}/metrics")
    values, labels = parse_metrics(text)
    return {
        "t": round(time.time(), 3),
        "kv": values.get("vllm:kv_cache_usage_perc", 0.0),
        "running": values.get("vllm:num_requests_running", 0.0),
        "waiting": values.get("vllm:num_requests_waiting", 0.0),
        "preempt": values.get("vllm:num_preemptions_total", 0.0),
        "pq": values.get("vllm:prefix_cache_queries_total", 0.0),
        "ph": values.get("vllm:prefix_cache_hits_total", 0.0),
        "prompt_tok": values.get("vllm:prompt_tokens_total", 0.0),
        "gen_tok": values.get("vllm:generation_tokens_total", 0.0),
        "success": values.get("vllm:request_success_total", 0.0),
    }, labels.get("vllm:cache_config_info", {})


# ---------------------------------------------------------------------------
# 高频采样线程：默认 100 ms 一次 /metrics，把瞬时值记成时间序列
# ---------------------------------------------------------------------------
class Sampler(threading.Thread):
    KEYS = ("t", "kv", "running", "waiting", "preempt", "pq", "ph",
            "prompt_tok", "gen_tok", "success")

    def __init__(self, port, interval=0.1):
        super().__init__(daemon=True)
        self.port = port
        self.interval = interval
        self.samples = []
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.err = None

    def run(self):
        while not self.stop_evt.is_set():
            t0 = time.time()
            try:
                snap, _ = read_metrics(self.port)
                with self.lock:
                    self.samples.append(snap)
                    if len(self.samples) > 1200:      # 只留最近 ~120 s
                        del self.samples[: len(self.samples) - 900]
            except Exception as exc:  # noqa: BLE001
                self.err = repr(exc)
            left = self.interval - (time.time() - t0)
            if left > 0:
                time.sleep(left)

    def window(self, t0, t1):
        with self.lock:
            return [dict(s) for s in self.samples if t0 <= s["t"] <= t1]

    def counter_delta(self, t0, t1):
        """窗口内 counter 增量（用窗口首尾样本）-- 用于 prefix cache 统计。"""
        win = self.window(t0, t1)
        if len(win) < 2:
            return {k: 0.0 for k in ("pq", "ph", "prompt_tok", "gen_tok", "success", "preempt")}
        return {k: win[-1][k] - win[0][k] for k in ("pq", "ph", "prompt_tok", "gen_tok", "success", "preempt")}

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=2)


# ---------------------------------------------------------------------------
# Prompt 构造
# ---------------------------------------------------------------------------
def tokenize_len(text, port):
    try:
        out = http_post_json(f"http://127.0.0.1:{port}/tokenize",
                             {"model": "kvprobe", "prompt": text}, timeout=30)
        return int(out.get("count", 0))
    except Exception:  # noqa: BLE001
        return None


def build_prompt(target_tokens, port, seed_tag=""):
    """用重复英文构造约 target_tokens 个 token 的 prompt。

    通过 /tokenize 迭代校准词数，误差控制在 ~1% 内。
    seed_tag 加在最前面：给每条 prompt 一个唯一前缀，破坏 prefix cache 的块哈希链；
    需要"完全相同"时传同一个 seed_tag 即可。
    """
    head = (seed_tag + " ") if seed_tag else ""
    words = FILLER.split()
    guess = max(8, int(target_tokens / 1.30))     # 英文平均 ~1.3 token/word

    def make(n):
        return head + " ".join((words * (n // len(words) + 1))[:n])

    text = make(guess)
    count = tokenize_len(text, port)
    for _ in range(6):
        if count is None or abs(count - target_tokens) <= max(2, target_tokens * 0.01):
            break
        guess = max(4, int(guess * target_tokens / max(count, 1)))
        text = make(guess)
        count = tokenize_len(text, port)
    return text


# ---------------------------------------------------------------------------
# 单请求：同步 /v1/completions，记录耗时和 usage
# ---------------------------------------------------------------------------
def one_request(port, model, prompt, max_tokens, timeout=600):
    t0 = time.perf_counter()
    try:
        resp = http_post_json(
            f"http://127.0.0.1:{port}/v1/completions",
            {"model": model, "prompt": prompt, "max_tokens": max_tokens,
             "temperature": 0, "ignore_eos": True},
            timeout=timeout,
        )
        usage = resp.get("usage") or {}
        return {"ok": True, "e2e_s": round(time.perf_counter() - t0, 3),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens")}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "e2e_s": round(time.perf_counter() - t0, 3), "error": repr(exc)}


# ---------------------------------------------------------------------------
# 场景实现
# ---------------------------------------------------------------------------
def scenario_calibration(port, model, sample, denom_blocks, block_size):
    """单请求校验：kv% = ceil(上下文 token / block) / (块池可用块数)，是瞬时占用不是命中率。"""
    prompt = build_prompt(4000, port, seed_tag="calibration-fixed")
    cfg = {"concurrency": 1, "prompt_tokens_target": 4000, "max_tokens": 512}
    t0 = time.time()
    result = one_request(port, model, prompt, cfg["max_tokens"])
    t1 = time.time()
    timeline = sample.window(t0, t1 + 0.6)
    peak = max((p["kv"] for p in timeline), default=0.0)
    total_tokens = (result.get("prompt_tokens") or 0) + (result.get("completion_tokens") or 0)
    expected_blocks = math.ceil(total_tokens / block_size) if total_tokens else None
    return {
        "name": "calibration",
        "desc": "单条 ~4000 token prompt + 512 token 生成：验证 kv% 的分子=已用 block、分母=块池",
        "config": cfg,
        "result": result,
        "expected_blocks": expected_blocks,
        "expected_kv_pct": round(expected_blocks / denom_blocks * 100, 3) if expected_blocks else None,
        "measured_peak_kv_pct": round(peak * 100, 3),
        "peak_kv": peak,
        "timeline": timeline,
    }


def scenario_baseline(port, model, sample, denom_blocks, block_size):
    """基线：8 个短请求，和 /study 压测默认配置同量级（并发 8 / 输入 128 / 输出 128）。"""
    nonce = format(random.randrange(16 ** 6), "06x")
    prompt = build_prompt(128, port, seed_tag=f"base-{nonce}")
    cfg = {"concurrency": 8, "num_requests": 8, "prompt_tokens_target": 128, "max_tokens": 128}
    t0 = time.time()
    ctr0 = read_metrics(port)[0]
    with ThreadPoolExecutor(max_workers=cfg["concurrency"]) as pool:
        rows = list(pool.map(lambda _: one_request(port, model, prompt, cfg["max_tokens"]),
                             range(cfg["num_requests"])))
    t1 = time.time()
    ctr1 = read_metrics(port)[0]
    timeline = sample.window(t0, t1 + 0.4)
    prompt_tok = sum(r.get("prompt_tokens") or 0 for r in rows if r["ok"])
    gen_tok = sum(r.get("completion_tokens") or 0 for r in rows if r["ok"])
    expected_blocks = math.ceil((prompt_tok + gen_tok) / block_size) if prompt_tok else None
    return {
        "name": "baseline",
        "desc": "8 个短请求（同一条 ~128-token prompt，并发 8，输出 128），模拟 /study 默认压测",
        "config": cfg,
        "requests": rows,
        "wall_s": round(t1 - t0, 3),
        "actual_prompt_tokens": prompt_tok,
        "actual_completion_tokens": gen_tok,
        "expected_blocks_if_all_concurrent": expected_blocks,
        "expected_kv_pct": round(expected_blocks / denom_blocks * 100, 2) if expected_blocks else None,
        "peak_kv": max((p["kv"] for p in timeline), default=0.0),
        "peak_running": max((p["running"] for p in timeline), default=0.0),
        "prefix_cache": {
            "queries_delta": ctr1["pq"] - ctr0["pq"],
            "hits_delta": ctr1["ph"] - ctr0["ph"],
        },
        "timeline": timeline,
    }


def scenario_long(port, model, sample, cap_tokens, denom_blocks, block_size):
    """长上下文压测：同一批 ~6500-token 长 prompt（各自前缀唯一，KV 无法被 prefix cache 共享），
    用 3 档并发观察 kv% 平台与 waiting 增长：
      fit      并发正好塞满 ~90% 容量
      conc8    并发 8（超出容量 -> 排队）
      conc16   并发 16（严重超出容量 -> 排队更长，kv% 封顶）
    """
    target = 6500
    max_tokens = 64
    base_cfg = {"prompt_tokens_target": target, "max_tokens": max_tokens}

    # 先构造一条参考 prompt 拿到精确 token 数，再估算"塞满"的并发
    probe_prompt = build_prompt(target, port, seed_tag="long-ref")
    req_len = tokenize_len(probe_prompt, port) or target
    fit = max(1, int(cap_tokens * 0.90 / req_len))
    concs = sorted({fit, 8, 16})
    runs = []

    for conc in concs:
        payloads = [
            build_prompt(req_len, port, seed_tag=f"long-c{conc}-{i:02d}-{random.randrange(16 ** 6):06x}")
            for i in range(conc)
        ]
        t0 = time.time()
        ctr0 = read_metrics(port)[0]
        results = []
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futures = [pool.submit(one_request, port, model, p, max_tokens) for p in payloads]
            for fut in futures:
                results.append(fut.result())
        t1 = time.time()
        ctr1 = read_metrics(port)[0]
        timeline = sample.window(t0, t1 + 0.6)
        admitted = max((p["running"] for p in timeline), default=0.0)
        expected_blocks = int(admitted) * math.ceil((req_len + max_tokens) / block_size) if admitted else None
        runs.append({
            "label": f"conc{conc}",
            "concurrency": conc,
            "config": {**base_cfg, "concurrency": conc, "prompt_len_actual": req_len,
                       "unique_prefix_per_request": True},
            "requests_ok": sum(1 for r in results if r["ok"]),
            "requests": results,
            "wall_s": round(t1 - t0, 3),
            "peak_kv": max((p["kv"] for p in timeline), default=0.0),
            "peak_running": max((p["running"] for p in timeline), default=0.0),
            "peak_waiting": max((p["waiting"] for p in timeline), default=0.0),
            "expected_blocks_at_peak_running": expected_blocks,
            "expected_kv_pct": round(expected_blocks / denom_blocks * 100, 2) if expected_blocks else None,
            "preemptions_delta": ctr1["preempt"] - ctr0["preempt"],
            "timeline": timeline,
        })

    return {
        "name": "long_context",
        "desc": ("~6500-token 长 prompt，每条唯一前缀（KV 不能被 prefix cache 共享）；"
                 f"并发 {concs}：fit 档把块池塞到 ~90%，8/16 档超出容量只能排队"),
        "capacity_tokens": cap_tokens,
        "block_size": block_size,
        "fit_concurrency": fit,
        "runs": runs,
    }


def _prefix_case(port, model, seeds, target_tokens):
    """按顺序发若干请求，用前后两次 /metrics 的 counter 差值算单请求 prefix 命中率。"""
    cases = []
    for idx, seed in enumerate(seeds):
        prompt = build_prompt(target_tokens, port, seed_tag=seed)
        pre = read_metrics(port)[0]
        r = one_request(port, model, prompt, 8)
        post = read_metrics(port)[0]
        dq = post["pq"] - pre["pq"]
        dh = post["ph"] - pre["ph"]
        cases.append({
            "idx": idx,
            "seed_tag": seed,
            "prompt_tokens": r.get("prompt_tokens"),
            "ok": r.get("ok"),
            "e2e_s": r.get("e2e_s"),
            "prefix_cache_queries_delta": dq,
            "prefix_cache_hits_delta": dh,
            "hit_rate": round(dh / dq, 4) if dq else None,
        })
    total_q = sum(c["prefix_cache_queries_delta"] for c in cases)
    total_h = sum(c["prefix_cache_hits_delta"] for c in cases)
    return cases, {
        "prefix_cache_queries_delta": total_q,
        "prefix_cache_hits_delta": total_h,
        "hit_rate": round(total_h / total_q, 4) if total_q else None,
    }


def scenario_prefix(port, model):
    """前缀缓存：同一 prompt×2 vs 互不相同 prompt×2 vs 冷启动单条。"""
    target = 3000
    nonce = format(random.randrange(16 ** 6), "06x")
    same_cases, same_tot = _prefix_case(port, model, [f"prefix-same-{nonce}"] * 2, target)
    uniq_cases, uniq_tot = _prefix_case(
        port, model, [f"prefix-a-{nonce}-1c9e", f"prefix-b-{nonce}-8b2f"], target)
    cold_cases, cold_tot = _prefix_case(port, model, [f"prefix-cold-{nonce}"], target)
    return {
        "name": "prefix",
        "desc": ("相同 prompt 连发两次 vs 两条不同 prompt：计数器是累计 counter，"
                 "用每个请求前后的差值算单请求命中率（第二次命中时 e2e 明显更短）"),
        "same_prompt_pair": {"cases": same_cases, "total": same_tot},
        "distinct_prompt_pair": {"cases": uniq_cases, "total": uniq_tot},
        "cold_single": {"cases": cold_cases, "total": cold_tot},
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def derive_kv_facts(cache_info):
    block_size = int(cache_info.get("block_size", 64))
    num_blocks = int(cache_info.get("num_gpu_blocks", 0))
    cap_tokens = int(cache_info.get("kv_cache_size_tokens", 0)) or num_blocks * block_size
    # 实测：kv% 的分母是 (num_gpu_blocks - 1)。vLLM v1 在启用 prefix caching 时
    # 保留 1 个 null block 做 padding，不计入使用率的分母。
    denom_blocks = num_blocks - 1
    pool_bytes = cap_tokens * BYTES_PER_TOKEN
    gib = 1024 ** 3
    return {
        "block_size": block_size,
        "num_gpu_blocks": num_blocks,
        "usage_denominator_blocks": denom_blocks,
        "capacity_tokens": cap_tokens,
        "bytes_per_token": BYTES_PER_TOKEN,
        "bytes_per_block": block_size * BYTES_PER_TOKEN,
        "pool_gib": round(pool_bytes / gib, 3),
        "pool_mib": round(pool_bytes / 1024 / 1024, 1),
        "seq_2048_tokens_mib": round(2048 * BYTES_PER_TOKEN / 1024 / 1024, 2),
        "seq_2048_usage_pct": round(math.ceil(2048 / block_size) / denom_blocks * 100, 3),
        "seq_8192_tokens_mib": round(8192 * BYTES_PER_TOKEN / 1024 / 1024, 2),
        "seq_8192_usage_pct": round(math.ceil(8192 / block_size) / denom_blocks * 100, 3),
        "max_concurrency_2048": cache_info.get("kv_cache_max_concurrency"),
        "max_concurrency_8192": round(cap_tokens / 8192, 2),
        "enable_prefix_caching": cache_info.get("enable_prefix_caching"),
        "prefix_hash_algo": cache_info.get("prefix_caching_hash_algo"),
    }


def main():
    ap = argparse.ArgumentParser(description="KV cache 占用率复现实验")
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--model", default="kvprobe")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "kvcache_data.json"))
    ap.add_argument("--interval", type=float, default=0.1, help="采样周期（秒），默认 0.1")
    ap.add_argument("--scenario", default="all",
                    choices=["all", "calibration", "baseline", "long", "prefix"])
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    version = json.loads(http_get(f"{base}/version"))
    first, cache_info = read_metrics(args.port)
    if not cache_info:
        sys.exit("拿不到 vllm:cache_config_info，实例可能还没 ready")
    facts = derive_kv_facts(cache_info)
    print(f"[probe] vLLM {version.get('version')} kv_facts={facts}")

    sampler = Sampler(args.port, args.interval)
    sampler.start()
    time.sleep(1.2)                       # 先采一段空闲基线
    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "vllm_version": version.get("version"),
        "instance": {
            "port": args.port,
            "served_model_name": args.model,
            "model": "/models/SmolLM2-135M-Instruct",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.10,
            "enable_prefix_caching": True,
            "note": "实验实例 :8003，与正式实例 :8001 隔离；实验结束即停",
        },
        "model_arch": {
            "layers": N_LAYERS, "kv_heads": N_KV_HEADS, "head_dim": HEAD_DIM,
            "dtype": "bf16", "bytes_per_elem": BYTES_PER_ELEM, "gqa": "9 Q / 3 KV",
        },
        "cache_config_info": cache_info,
        "kv_facts": facts,
        "sampling_interval_s": args.interval,
        "idle_before": first,
    }
    out = {"meta": meta, "scenarios": {}}

    def need(name):
        return args.scenario in ("all", name)

    try:
        if need("calibration"):
            print("[probe] calibration ...")
            sc = scenario_calibration(args.port, args.model, sampler,
                                      facts["usage_denominator_blocks"], facts["block_size"])
            out["scenarios"]["calibration"] = sc
            print("        measured peak=%.2f%%  expected=%.2f%%  blocks=%s" % (
                sc["measured_peak_kv_pct"], sc["expected_kv_pct"] or 0, sc["expected_blocks"]))
        if need("baseline"):
            print("[probe] baseline ...")
            sc = scenario_baseline(args.port, args.model, sampler,
                                   facts["usage_denominator_blocks"], facts["block_size"])
            out["scenarios"]["baseline"] = sc
            print("        wall=%.2fs peak kv=%.2f%% (expected %.2f%%) running=%.0f" % (
                sc["wall_s"], sc["peak_kv"] * 100, sc["expected_kv_pct"] or 0, sc["peak_running"]))
        if need("long"):
            print("[probe] long_context ...")
            sc = scenario_long(args.port, args.model, sampler, facts["capacity_tokens"],
                               facts["usage_denominator_blocks"], facts["block_size"])
            out["scenarios"]["long_context"] = sc
            for run in sc["runs"]:
                print("        %-6s conc=%-2d wall=%5.2fs peak kv=%5.1f%% running=%.0f waiting=%.0f preempt=%.0f" % (
                    run["label"], run["concurrency"], run["wall_s"], run["peak_kv"] * 100,
                    run["peak_running"], run["peak_waiting"], run["preemptions_delta"]))
        time.sleep(1.0)
        if need("prefix"):
            print("[probe] prefix ...")
            out["scenarios"]["prefix"] = scenario_prefix(args.port, args.model)
            p = out["scenarios"]["prefix"]
            for key in ("same_prompt_pair", "distinct_prompt_pair", "cold_single"):
                tot = p[key]["total"]
                print("        %-18s queries+=%-7.0f hits+=%-7.0f rate=%s" % (
                    key, tot["prefix_cache_queries_delta"], tot["prefix_cache_hits_delta"],
                    ("%.1f%%" % (tot["hit_rate"] * 100)) if tot["hit_rate"] is not None else "n/a"))
    finally:
        sampler.stop()
        idle, _ = read_metrics(args.port)
        out["idle_after"] = idle

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"[probe] wrote {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
