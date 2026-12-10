#!/usr/bin/env python3
"""Batch-run all remaining benchmarks on both deployed models.

Writes incremental results to batch_eval_results.json and prints one line per run.
"""
import http.client
import json
import os
import time

HOST, PORT = "127.0.0.1", 8010
BASE_DIR = "/mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup"
OUT = os.path.join(BASE_DIR, "batch_eval_results.json")

MODELS = [
    ("http://127.0.0.1:8002/v1", "qwen3.5-0.8b"),
    ("http://127.0.0.1:8003/v1", "nemotron-3.5-bolt-e2b"),
]

# (task, runner, limit)
TASKS = [
    # native runner（快，本地加载数据集）
    ("mmlu_pro", "native", 100),
    ("ceval-valid", "native", 100),
    ("gpqa_diamond_cot_zeroshot", "native", 100),
    ("mmlu", "native", 100),
    ("gsm8k", "native", 100),
    # chat runner（lm_eval local-chat-completions）
    ("mmlu_redux_generative", "lm_eval_chat", 50),
    ("ifeval", "lm_eval_chat", 50),
    ("mmlu_prox_en", "lm_eval_chat", 50),
    ("minerva_math", "lm_eval_chat", 50),
    # completions runner（loglikelihood）
    ("hellaswag", "lm_eval_completions", 50),
    ("arc_challenge", "lm_eval_completions", 50),
    ("winogrande", "lm_eval_completions", 50),
    ("truthfulqa_mc2", "lm_eval_completions", 50),
    ("include_base_44_chinese", "lm_eval_completions", 50),
]

TIMEOUT_S = 900


def req(method, path, body=None, timeout=60):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    data = json.dumps(body) if body is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    conn.request(method, path, data, headers)
    raw = conn.getresponse().read().decode("utf-8", "replace")
    conn.close()
    try:
        return json.loads(raw), None
    except ValueError:
        return None, raw


def wait_idle(max_wait=1800):
    """等上一个 run 结束（409 时调用）。"""
    end = time.time() + max_wait
    while time.time() < end:
        runs, _ = req("GET", "/api/runs")
        if not runs:
            return True
        active = [r for r in (runs.get("runs") or []) if r.get("status") == "running"]
        if not active:
            return True
        time.sleep(5)
    return False


def run_one(base, model, task, runner, limit):
    body = {
        "task": task, "limit": limit, "thinking": False, "runner": runner,
        "batch_size": 4, "model_base": base,
        # loglikelihood 类任务必须关闭 chat template，否则会被判成 chat 模式而拒绝
        "apply_chat_template": runner != "lm_eval_completions",
    }
    for attempt in range(3):
        resp, err = req("POST", "/api/runs", body)
        if resp and resp.get("id"):
            break
        if err and "409" in str(err):
            wait_idle()
            continue
        return {"status": "start_error", "error": str(err or resp)[:400]}
    else:
        return {"status": "start_error", "error": "too many retries"}

    rid = resp["id"]
    started = time.time()
    while time.time() - started < TIMEOUT_S:
        time.sleep(5)
        r, _ = req("GET", "/api/runs/" + rid)
        if not r:
            continue
        st = r.get("status")
        if st == "running":
            continue
        rows = r.get("result_rows") or []
        info = rows[0] if rows else {}
        return {
            "status": st,
            "run_id": rid,
            "duration_s": r.get("duration_s"),
            "task": task,
            "score": info.get("score"),
            "samples": info.get("samples"),
            "official": info.get("official_score"),
            "official_source": info.get("official_source"),
            "delta": info.get("delta"),
            "metric": info.get("metric"),
            "error": (r.get("error") or "")[:300] if st == "error" else None,
        }
    # 超时：取消
    try:
        req("POST", "/api/runs/%s/cancel" % rid, {})
    except Exception:
        pass
    return {"status": "timeout", "run_id": rid, "task": task}


def main():
    results = []
    if os.path.exists(OUT):
        try:
            with open(OUT, encoding="utf-8") as fh:
                results = json.load(fh).get("results") or []
        except Exception:
            results = []
    # 只跳过“成功”的；失败的会在本轮重试
    done = {(r["model"], r["task"]) for r in results if r.get("status") == "done"}
    results = [r for r in results if r.get("status") == "done"]

    for base, model in MODELS:
        for task, runner, limit in TASKS:
            key = (model, task)
            if key in done:
                print(f"skip {model} {task} (already done)", flush=True)
                continue
            t0 = time.time()
            print(f"RUN {model} {task} runner={runner} limit={limit}", flush=True)
            res = run_one(base, model, task, runner, limit)
            # 429 / 限流类错误：等一个窗口后重试一次
            err_text = str(res.get("error") or "")
            if res.get("status") != "done" and ("429" in err_text or "rate limit" in err_text.lower()):
                print("  .. rate limited, wait 90s and retry", flush=True)
                time.sleep(90)
                res = run_one(base, model, task, runner, limit)
                err_text = str(res.get("error") or "")
            res.update({"model": model, "base": base, "runner": runner, "limit": limit})
            results.append(res)
            with open(OUT, "w", encoding="utf-8") as fh:
                json.dump({"updated_at": time.time(), "results": results}, fh,
                          ensure_ascii=False, indent=1)
            print("  -> %s score=%s n=%s dur=%ss err=%s (%.0fs)" % (
                res.get("status"), res.get("score"), res.get("samples"),
                res.get("duration_s"), str(res.get("error") or "")[:120],
                time.time() - t0), flush=True)
            time.sleep(8)  # 放慢节奏，避免触发 hf-mirror 限流

    ok = [r for r in results if r.get("status") == "done"]
    print(f"\nDONE: {len(ok)}/{len(results)} succeeded", flush=True)
    print(json.dumps([{k: r.get(k) for k in ("model", "task", "score", "samples", "official")}
                      for r in ok], ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
