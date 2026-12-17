import json
from pathlib import Path

ROOT = Path(r"C:\Users\admin\Documents\llm-study\bench\nemotron-decision")
RES = ROOT / "results"
SRC = ROOT / "source/data"


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


idx = load(SRC / "jev-space-index.json")
jev = idx["jev"]
nem = next(m for m in idx["models"] if "Nemotron-3.5-Decision" in (m.get("name") or ""))
jev_results = jev.get("results") or {}
nem_results = nem.get("results") or {}


def official(bid):
    return {
        "jev": (jev_results.get(str(bid)) or {}).get("score"),
        "nemotron_official": (nem_results.get(str(bid)) or {}).get("score"),
        "metric": ((nem_results.get(str(bid)) or {}).get("metric")),
    }


comparison = {
    "sources": {
        "decision_index": "https://huggingface.co/spaces/multimodalart/jev-decision-index (data/index.json, generated 2026-12-12T11:17:10Z, 0.4.1; Jev 1.14 lab run; Nemotron-3.5-Decision-8B)",
        "jevbench": "https://huggingface.co/datasets/JevBench/jevbench and pip jevbench==0.1.0",
        "evalsafe": "https://huggingface.co/datasets/typesafeAI/evalsafe-onet",
        "when2call": "https://huggingface.co/datasets/nvidia/When2Call",
        "banking77": "https://huggingface.co/datasets/PolyAI/banking77",
        "clinc150": "https://huggingface.co/datasets/clinc/clinc_oos",
        "nemotron_card": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
        "aa_article": "https://artificialanalysis.ai/articles/nvidia-nemotron-3-5-decision",
    },
    "index_level": {
        "jev_decision_index_0_4_1": {
            "jev_1_14": {
                "full": jev.get("scores", {}).get("balanced_skill"),
                "public": jev.get("scores", {}).get("public_skill"),
                "breadth": jev.get("scores", {}).get("breadth_skill"),
                "raw_balanced": jev.get("scores", {}).get("balanced_raw"),
            },
            "nemotron_3_5_decision_8b": {
                "full": nem.get("scores", {}).get("balanced_skill"),
                "public": nem.get("scores", {}).get("public_skill"),
                "breadth": nem.get("scores", {}).get("breadth_skill"),
                "raw_balanced": nem.get("scores", {}).get("balanced_raw"),
            },
            "note": "Published leaderboard values; Nemotron used NVFP4 throughput mode on RTX PRO 6000; Jev used its API. These are not locally reproduced.",
        },
        "aa_decision_index_v2_1": {
            "jev_1_14": 66,
            "nemotron_3_5_decision_8b": 66,
            "note": "Published Artificial Analysis Decision Index values; not locally reproduced.",
        },
    },
    "local": {},
}

# JevBench-mini local
js = load(RES / "jevbench-mini/summary.json")
if js:
    comparison["local"]["jevbench_mini"] = {
        "metric": "JevBench coherence overall (0-1)",
        "n_requests": 1248,
        "suite": "jevbench-mini",
        "overall": js.get("overall"),
        "dimensions": js.get("dimensions"),
        "concurrency": js.get("concurrency"),
        "layout": "accuracy (state_sees_own_question)",
        "config_note": "vLLM 0.36 nightly; BF16->online FP8; max_model_len 8192; one server replica, sequential requests",
        "jev_published_same_suite": None,
        "jevbench_reference_baselines": {
            "uniform": 0.8941176470588236,
            "open_jev_9b": 0.8385457516339869,
        },
        "note": "TypeSafe Jev is not in the public JevBench leaderboard rows; JevBench is JEV's metamorphic coherence benchmark. Reference baselines listed are from JevBench/jevbench data/leaderboard.jsonl.",
    }

# When2Call local
ws = load(RES / "when2call/fp8-throughput-12k/summary.json")
if ws:
    off = official(62)
    comparison["local"]["when2call"] = {
        "metric": "accuracy",
        "n": ws.get("n"),
        "answered": ws.get("answered"),
        "local": ws.get("accuracy"),
        "local_answered": ws.get("accuracy_answered"),
        "jev_published": off["jev"],
        "nemotron_official": off["nemotron_official"],
        "source_official": "Jev Decision Index 0.4.1 data/index.json, benchmark 62 (When2Call)",
        "layout": ws.get("layout"),
        "concurrency": ws.get("concurrency"),
        "elapsed_s": ws.get("elapsed_s"),
        "protocol": ws.get("protocol"),
        "config_note": ws.get("server"),
    }

# classification local
for key, bid, summary_path in [
    ("banking77", 4, RES / "banking77/fp8-throughput-12k-min/summary.json"),
    ("clinc150", 5, RES / "clinc150/fp8-throughput-12k-min/summary.json"),
]:
    cs = load(summary_path)
    if cs:
        off = official(bid)
        comparison["local"][key] = {
            "metric": "macro-F1",
            "n": cs.get("n"),
            "answered": cs.get("answered"),
            "local": cs.get("macro_f1_all"),
            "local_answered": cs.get("macro_f1_answered"),
            "accuracy": cs.get("accuracy"),
            "jev_published": off["jev"],
            "nemotron_official": off["nemotron_official"],
            "layout": cs.get("layout"),
            "criteria": cs.get("criteria"),
            "concurrency": cs.get("concurrency"),
            "elapsed_s": cs.get("elapsed_s"),
            "protocol": cs.get("protocol"),
            "config_note": cs.get("server"),
        }

# EvalSafe local
es = load(RES / "evalsafe/fp8-throughput-12k-grouped/summary.json")
if es:
    comparison["local"]["evalsafe_onet"] = {
        "metric": "overall_performance (noul/choice 1-JSD base 2; score 1-mean error/range; equal-weight type mean)",
        "n": es.get("n"),
        "answered": es.get("answered"),
        "local": es.get("overall_performance"),
        "by_kind": es.get("by_kind"),
        "jev_published": es.get("jev_published_overall"),
        "jev_version": "typesafe/jev-1.13.0 (dataset snapshot 2026-09-29)",
        "nemotron_official_aa_evalsafe_component": 83,
        "nemotron_official_aa_note": "Artificial Analysis EvalSafe-O*NET-AA component (NVFP4 throughput): score 83, 76% accuracy, 0.14 Brier; not the same as the EvalSafe O*NET consensus-overall metric used here.",
        "layout": es.get("layout"),
        "mode": es.get("mode"),
        "concurrency": es.get("concurrency"),
        "elapsed_s": es.get("elapsed_s"),
        "protocol": es.get("protocol"),
        "config_note": es.get("server"),
    }

out = RES / "comparison.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(comparison, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print("wrote", out)
print()
print("=== available local results ===")
for k, v in comparison["local"].items():
    print(k, "->", json.dumps(v, ensure_ascii=False)[:600])
print()
print("=== index-level ===")
print(json.dumps(comparison["index_level"], ensure_ascii=False, indent=2))
