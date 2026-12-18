#!/usr/bin/env python3
"""Build the decision-model comparison snapshot shown on /study/eval.

Reads the completed local Nemotron-3.5-Decision-8B, Elephant-1 9B (Tusk INT8),
Strata+Qwen4 (Qwen4-35B-A3B) and OpenCode Go DeepSeek V4.1 Flash
(thinking off and thinking on) evaluation artifacts, computes supplementary hard-label accuracy for the
probability-oriented suites, and writes the static snapshot consumed by
docs/eval.html.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
NEMO = ROOT / "bench" / "nemotron-decision"
DOCS_DATA = ROOT / "docs" / "data"
AUDIT = ROOT / "bench" / "qwen4-strata" / "results" / "decision-evaluation-audit.json"

JEV = {
    "when2call": 0.8165,
    "banking77": 0.7994,
    "clinc150": 0.9028,
    "evalsafe": 0.9338604228141348,
}
NEMOTRON_OFFICIAL = {
    "when2call": 0.9148,
    "banking77": 0.9153,
    "clinc150": 0.9668,
}


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def pct(value) -> str:
    return "—" if value is None else f"{float(value) * 100:.2f}%"


def dec4(value) -> str:
    return "—" if value is None else f"{float(value):.4f}"


def argmax_label(probs) -> str | None:
    if not isinstance(probs, dict) or not probs:
        return None
    return max(probs, key=lambda key: float(probs[key]))


def evalsafe_selection_accuracy(path: Path) -> dict:
    """Hard-label accuracy from the same predictions used for the JSD objective.

    noul: argmax(true,false) of consensus vs predicted p_true (threshold 0.5).
    choice: argmax option of consensus vs predicted distribution.
    score: argmax level of consensus vs predicted distribution.
    """
    counts = Counter()
    correct = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            kind = row.get("kind")
            target = row.get("target") or {}
            prediction = row.get("prediction") or {}
            counts[kind] += 1
            if not row.get("ok") or not prediction:
                continue
            if kind == "noul":
                t = float(target.get("p_true") or 0.0) >= 0.5
                p = float(prediction.get("p_true") or 0.0) >= 0.5
                if t == p:
                    correct[kind] += 1
            elif kind in ("choice", "score"):
                tp = target.get("probabilities") or target.get("raw_probabilities")
                pp = prediction.get("probabilities")
                t_label = argmax_label(tp)
                p_label = argmax_label(pp)
                if t_label is not None and t_label == p_label:
                    correct[kind] += 1
    n = sum(counts.values())
    total = sum(correct.values())
    return {
        "n": n,
        "correct": total,
        "accuracy": total / n if n else None,
        "by_kind": {
            kind: {
                "n": counts[kind],
                "correct": correct[kind],
                "accuracy": correct[kind] / counts[kind] if counts[kind] else None,
            }
            for kind in sorted(counts)
        },
    }


def jevbench_base_accuracy(result_path: Path, questions_path: Path) -> dict:
    """Accuracy on JevBench base questions with known gold labels.

    JevBench's public score is coherence; the supplementary accuracy follows
    its own convention of scoring the unchanged base answers only and skipping
    gold == "unknown".
    """
    result = load_json(result_path)
    questions = [
        json.loads(line)
        for line in questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    bases = result.get("bases") or {}
    counts = Counter()
    correct = Counter()
    unknown = 0
    missing = 0
    for question in questions:
        case = question["case_id"]
        key = question["question_key"]
        base = (bases.get(case) or {}).get("base")
        if base is None or key not in base:
            missing += 1
            continue
        gold = str(question["gold"])
        if gold.strip().lower() == "unknown":
            unknown += 1
            continue
        probs = base[key]
        pred = max(probs, key=lambda k: float(probs[k]))
        counts[question["type"]] += 1
        if str(pred).lower() == gold.lower():
            correct[question["type"]] += 1
    n = sum(counts.values())
    total = sum(correct.values())
    return {
        "n": n,
        "correct": total,
        "accuracy": total / n if n else None,
        "unknown_gold": unknown,
        "missing_from_bases": missing,
        "by_type": {
            kind: {
                "n": counts[kind],
                "correct": correct[kind],
                "accuracy": correct[kind] / counts[kind] if counts[kind] else None,
            }
            for kind in sorted(counts)
        },
    }


def cell(display, sub="", tag=""):
    return {"display": display, "sub": sub, **({"tag": tag} if tag else {})}


def main():
    nemo_when = load_json(NEMO / "results/when2call/fp8-throughput-12k/summary.json")
    nemo_bank = load_json(NEMO / "results/banking77/fp8-throughput-12k-min/summary.json")
    nemo_clinc = load_json(NEMO / "results/clinc150/fp8-throughput-12k-min/summary.json")
    nemo_safe = load_json(NEMO / "results/evalsafe/fp8-throughput-12k-grouped/summary.json")
    nemo_jev = load_json(NEMO / "results/jevbench-mini/summary.json")

    qwen_when = load_json(NEMO / "results/when2call/qwen-strata/summary.json")
    qwen_bank = load_json(NEMO / "results/banking77/qwen-strata-min/summary.json")
    qwen_clinc = load_json(NEMO / "results/clinc150/qwen-strata-min/summary.json")
    qwen_safe = load_json(NEMO / "results/evalsafe/qwen-strata-grouped/summary.json")
    qwen_jev = load_json(NEMO / "results/jevbench-mini-qwen/summary.json")

    deepseek_when = load_json(
        NEMO / "results/when2call/deepseek-v4.1-flash/summary.json"
    )
    deepseek_bank = load_json(
        NEMO / "results/banking77/deepseek-v4.1-flash-min/summary.json"
    )
    deepseek_clinc = load_json(
        NEMO / "results/clinc150/deepseek-v4.1-flash-min/summary.json"
    )
    deepseek_safe = load_json(
        NEMO / "results/evalsafe/deepseek-v4.1-flash-grouped/summary.json"
    )
    deepseek_jev = load_json(
        NEMO / "results/jevbench-mini-deepseek/summary.json"
    )

    deepseek_thinking_when = load_json(
        NEMO / "results/when2call/deepseek-v4.1-flash-thinking/summary.json"
    )
    deepseek_thinking_bank = load_json(
        NEMO / "results/banking77/deepseek-v4.1-flash-thinking-min/summary.json"
    )
    deepseek_thinking_clinc = load_json(
        NEMO / "results/clinc150/deepseek-v4.1-flash-thinking-min/summary.json"
    )
    deepseek_thinking_safe = load_json(
        NEMO / "results/evalsafe/deepseek-v4.1-flash-thinking-grouped/summary.json"
    )
    deepseek_thinking_jev = load_json(
        NEMO / "results/jevbench-mini-deepseek-thinking/summary.json"
    )

    elephant_when = load_json(
        NEMO / "results/when2call/elephant-1-9b/summary.json"
    )
    elephant_bank = load_json(
        NEMO / "results/banking77/elephant-1-9b-min/summary.json"
    )
    elephant_clinc = load_json(
        NEMO / "results/clinc150/elephant-1-9b-min/summary.json"
    )
    elephant_safe = load_json(
        NEMO / "results/evalsafe/elephant-1-9b-grouped/summary.json"
    )
    elephant_jev = load_json(
        NEMO / "results/jevbench-mini-elephant/summary.json"
    )

    expected_n = {
        "nemotron when2call": (nemo_when, 3652),
        "nemotron banking77": (nemo_bank, 3080),
        "nemotron clinc150": (nemo_clinc, 5500),
        "nemotron evalsafe": (nemo_safe, 7500),
        "elephant when2call": (elephant_when, 3652),
        "elephant banking77": (elephant_bank, 3080),
        "elephant clinc150": (elephant_clinc, 5500),
        "elephant evalsafe": (elephant_safe, 7500),
        "qwen when2call": (qwen_when, 3652),
        "qwen banking77": (qwen_bank, 3080),
        "qwen clinc150": (qwen_clinc, 5500),
        "qwen evalsafe": (qwen_safe, 7500),
        "deepseek when2call": (deepseek_when, 3652),
        "deepseek banking77": (deepseek_bank, 3080),
        "deepseek clinc150": (deepseek_clinc, 5500),
        "deepseek evalsafe": (deepseek_safe, 7500),
        "deepseek thinking when2call": (deepseek_thinking_when, 3652),
        "deepseek thinking banking77": (deepseek_thinking_bank, 3080),
        "deepseek thinking clinc150": (deepseek_thinking_clinc, 5500),
        "deepseek thinking evalsafe": (deepseek_thinking_safe, 7500),
    }
    for label, (summary, expected) in expected_n.items():
        if summary.get("n") != expected:
            raise SystemExit(f"{label}: expected n={expected}, got {summary.get('n')}")
        if int(summary.get("errors") or 0) != 0:
            raise SystemExit(f"{label}: {summary.get('errors')} errors; refusing to publish comparison")
    if qwen_safe.get("n_cases") != 150:
        raise SystemExit(f"qwen evalsafe: expected 150 cases, got {qwen_safe.get('n_cases')}")
    if elephant_safe.get("n_cases") != 150:
        raise SystemExit(
            "elephant evalsafe: expected 150 cases, got "
            f"{elephant_safe.get('n_cases')}"
        )
    if elephant_jev.get("overall") is None:
        raise SystemExit(
            "elephant jevbench: overall is null; refusing to publish comparison"
        )
    if qwen_jev.get("overall") is None:
        raise SystemExit("qwen jevbench: overall is null; refusing to publish comparison")
    if deepseek_safe.get("n_cases") != 150:
        raise SystemExit(
            f"deepseek evalsafe: expected 150 cases, got {deepseek_safe.get('n_cases')}"
        )
    if deepseek_jev.get("overall") is None:
        raise SystemExit(
            "deepseek jevbench: overall is null; refusing to publish comparison"
        )
    if deepseek_thinking_safe.get("n_cases") != 150:
        raise SystemExit(
            "deepseek thinking evalsafe: expected 150 cases, got "
            f"{deepseek_thinking_safe.get('n_cases')}"
        )
    if deepseek_thinking_jev.get("overall") is None:
        raise SystemExit(
            "deepseek thinking jevbench: overall is null; refusing to publish comparison"
        )

    nemo_safe_acc = evalsafe_selection_accuracy(
        NEMO / "results/evalsafe/fp8-throughput-12k-grouped/predictions.jsonl.gz"
    )
    qwen_safe_acc = evalsafe_selection_accuracy(
        NEMO / "results/evalsafe/qwen-strata-grouped/predictions.jsonl.gz"
    )
    elephant_safe_acc = evalsafe_selection_accuracy(
        NEMO / "results/evalsafe/elephant-1-9b-grouped/predictions.jsonl.gz"
    )
    deepseek_safe_acc = evalsafe_selection_accuracy(
        NEMO / "results/evalsafe/deepseek-v4.1-flash-grouped/predictions.jsonl.gz"
    )
    deepseek_thinking_safe_acc = evalsafe_selection_accuracy(
        NEMO / "results/evalsafe/deepseek-v4.1-flash-thinking-grouped/predictions.jsonl.gz"
    )
    questions_path = NEMO / "source" / "data" / "jevbench-questions.jsonl"
    nemo_jev_acc = jevbench_base_accuracy(NEMO / "results/jevbench-mini/result.json", questions_path)
    qwen_jev_acc = jevbench_base_accuracy(
        NEMO / "results/jevbench-mini-qwen/result.json", questions_path
    )
    elephant_jev_acc = jevbench_base_accuracy(
        NEMO / "results/jevbench-mini-elephant/result.json", questions_path
    )
    deepseek_jev_acc = jevbench_base_accuracy(
        NEMO / "results/jevbench-mini-deepseek/result.json", questions_path
    )
    deepseek_thinking_jev_acc = jevbench_base_accuracy(
        NEMO / "results/jevbench-mini-deepseek-thinking/result.json", questions_path
    )

    rows = [
        {
            "id": "when2call",
            "name": "When2Call",
            "scale": "3,652 题 · 4 个动作选项",
            "metric": "accuracy",
            "systemone": cell(pct(nemo_when["accuracy"])),
            "elephant": cell(pct(elephant_when["accuracy"])),
            "qwen": cell(pct(qwen_when["accuracy"])),
            "deepseek": cell(pct(deepseek_when["accuracy"])),
            "deepseek_thinking": cell(pct(deepseek_thinking_when["accuracy"])),
            "jev": cell(pct(JEV["when2call"]), "Jev 1.14"),
            "official": cell(pct(NEMOTRON_OFFICIAL["when2call"]), "Nemotron 官方"),
        },
        {
            "id": "banking77",
            "name": "BANKING77",
            "scale": "3,080 题 · 77 类",
            "metric": "macro-F1",
            "systemone": cell(pct(nemo_bank["macro_f1_all"]), f"accuracy {pct(nemo_bank['accuracy'])}"),
            "elephant": cell(
                pct(elephant_bank["macro_f1_all"]),
                f"accuracy {pct(elephant_bank['accuracy'])}",
            ),
            "qwen": cell(pct(qwen_bank["macro_f1_all"]), f"accuracy {pct(qwen_bank['accuracy'])}"),
            "deepseek": cell(
                pct(deepseek_bank["macro_f1_all"]),
                f"accuracy {pct(deepseek_bank['accuracy'])}",
            ),
            "deepseek_thinking": cell(
                pct(deepseek_thinking_bank["macro_f1_all"]),
                f"accuracy {pct(deepseek_thinking_bank['accuracy'])}",
            ),
            "jev": cell(pct(JEV["banking77"]), "Jev 1.14"),
            "official": cell(pct(NEMOTRON_OFFICIAL["banking77"]), "Nemotron 官方"),
        },
        {
            "id": "clinc150",
            "name": "CLINC150+OOS",
            "scale": "5,500 题 · 151 类（含 OOS）",
            "metric": "macro-F1",
            "systemone": cell(pct(nemo_clinc["macro_f1_all"]), f"accuracy {pct(nemo_clinc['accuracy'])}"),
            "elephant": cell(
                pct(elephant_clinc["macro_f1_all"]),
                f"accuracy {pct(elephant_clinc['accuracy'])}",
            ),
            "qwen": cell(pct(qwen_clinc["macro_f1_all"]), f"accuracy {pct(qwen_clinc['accuracy'])}"),
            "deepseek": cell(
                pct(deepseek_clinc["macro_f1_all"]),
                f"accuracy {pct(deepseek_clinc['accuracy'])}",
            ),
            "deepseek_thinking": cell(
                pct(deepseek_thinking_clinc["macro_f1_all"]),
                f"accuracy {pct(deepseek_thinking_clinc['accuracy'])}",
            ),
            "jev": cell(pct(JEV["clinc150"]), "Jev 1.14"),
            "official": cell(pct(NEMOTRON_OFFICIAL["clinc150"]), "Nemotron 官方"),
        },
        {
            "id": "evalsafe",
            "name": "EvalSafe O*NET",
            "scale": "150 文档 · 7,500 题",
            "metric": "overall_performance",
            "systemone": cell(
                dec4(nemo_safe["overall_performance"]),
                f"argmax 准确率 {pct(nemo_safe_acc['accuracy'])}",
            ),
            "elephant": cell(
                dec4(elephant_safe["overall_performance"]),
                f"argmax 准确率 {pct(elephant_safe_acc['accuracy'])}",
            ),
            "qwen": cell(
                dec4(qwen_safe["overall_performance"]),
                f"argmax 准确率 {pct(qwen_safe_acc['accuracy'])}",
                "one-hot",
            ),
            "deepseek": cell(
                dec4(deepseek_safe["overall_performance"]),
                f"argmax 准确率 {pct(deepseek_safe_acc['accuracy'])}",
                "one-hot",
            ),
            "deepseek_thinking": cell(
                dec4(deepseek_thinking_safe["overall_performance"]),
                f"argmax 准确率 {pct(deepseek_thinking_safe_acc['accuracy'])} · 含 203 题回退",
                "one-hot",
            ),
            "jev": cell(dec4(JEV["evalsafe"]), "Jev 1.13.0"),
            "official": cell("AA 83", "异口径组件分"),
        },
        {
            "id": "jevbench",
            "name": "JevBench-mini",
            "scale": "240 cases · 1,248 requests",
            "metric": "coherence overall",
            "systemone": cell(
                dec4(nemo_jev["overall"]),
                f"base accuracy {pct(nemo_jev_acc['accuracy'])}",
            ),
            "elephant": cell(
                dec4(elephant_jev["overall"]),
                f"base accuracy {pct(elephant_jev_acc['accuracy'])}",
            ),
            "qwen": cell(
                dec4(qwen_jev["overall"]),
                f"base accuracy {pct(qwen_jev_acc['accuracy'])}",
                "one-hot",
            ),
            "deepseek": cell(
                dec4(deepseek_jev["overall"]),
                f"base accuracy {pct(deepseek_jev_acc['accuracy'])}",
                "one-hot",
            ),
            "deepseek_thinking": cell(
                dec4(deepseek_thinking_jev["overall"]),
                f"base accuracy {pct(deepseek_thinking_jev_acc['accuracy'])}",
                "one-hot",
            ),
            "jev": cell("—", "公开榜无 TypeSafe Jev 行"),
            "official": cell("—", "无直接条目"),
        },
    ]

    notes = [
        "Nemotron-3.5-Decision-8B（BF16 权重、在线 FP8，12K 上下文，vLLM 0.36 nightly）。"
        "沿用本轮对照前已完成的同题面结果，不重跑；When2Call / BANKING77 / CLINC150 / EvalSafe 用吞吐布局，"
        "JevBench 用默认精度布局；BANKING77 / CLINC150 为最小标签列表（无类别描述）。",
        "Elephant-1 9B（Base Labs / Baseten，Qwen3.5-9B 全量微调；MIT 修改 + Apache-2.0 基座；官方卡 9.4B、16K）。"
        "官方卡：Jev Decision Index 0.4 为 62.65 vs Jev 1.14 62.2，五个公开领域均高于 Jev 1.14，15B 以下最佳、并列第 8/208；"
        "另报 AA 决策指数复刻 65.2。官方 BF16 权重文件为 17.95GB，无法装进 16GB 卡，本轮改用 MIT 许可的独立推理引擎 "
        "Tusk 0.3.2 的 INT8 W8A8（Hadamard 旋转、--cpu-embed、--no-vision；模型常驻 6.46GiB、预分配 14.39GiB），"
        "在同样五个测试集与题面上并发 16 实测。Tusk 使用自身提示排版并忽略 read_kwargs；本机 INT8/Tusk 结果不是官方 BF16，"
        "也不是官方 Decision Index 提交。",
        "JEV 公开列仍为既有采集值（When2Call / BANKING77 / CLINC150：Jev 1.14；EvalSafe：Jev 1.13.0），未在本机运行；"
        "JevBench 公开榜无 TypeSafe Jev 条目。Elephant-1 官方卡的 62.65 vs 62.2 属于 Jev Decision Index 0.4 综合口径，"
        "与本页五个单集（不同任务、提示适配与分数尺度）不是同一计算；本表用它做同题面工程对照，不宣称复现 Jev Decision Index 或榜单。",
        "Strata+Qwen：Qwen4-35B-A3B（本地 IQ3_M 社区 uncensored 权重）在 Strata 0.2.28 上运行；"
        "thinking off、temperature 0、单引擎槽、64K 上下文。聊天模型仅回答单个选项，适配层把同一个 state / 问题 / 选项拼成选择题后返回 one-hot 概率。"
        "这是一个无 few-shot、thinking off 的本机低成本聊天基线，不应视为 Qwen 家族的质量上限。",
        "OpenCode Go + DeepSeek：DeepSeek V4.1 Flash 1214（deepseek-v4.1-flash，开源权重模型）通过 OpenCode Go 的 "
        "OpenAI 兼容 Chat Completions 接口运行；thinking disabled、temperature 0、同一题面/选项、并发 16。"
        "模型只输出一个选项编号，适配层同样回填 one-hot；这是无 few-shot、thinking off 的聊天基线。",
        "OpenCode Go + DeepSeek（thinking on）：同一 DeepSeek V4.1 Flash 1214、同一题面与适配层；"
        "thinking.type=enabled、reasoning effort 使用 API 默认（high）、temperature 0、max_tokens 4096、并发 16。"
        "这是无 few-shot 的 thinking 单次运行，不是 best-of-N 或原生概率校准。",
        "Qwen / DeepSeek（thinking off 与 thinking on）的 EvalSafe overall_performance 与 JevBench coherence 是把离散选择按 one-hot 代入原计分器的结果，不代表原生概率校准；"
        "小字 EvalSafe argmax 准确率（noul 按 0.5 阈值，choice/score 取分布 argmax）与 JevBench base accuracy "
        "是各系统都能计算的硬标签指标（JevBench 仅统计已知 gold 的 base 题）。",
        "Thinking on 的解析/上游限制：31,804 个问题组有 214 个发生一次自动重试（When2Call 2、EvalSafe 212）；"
        "重试后 9 个成功，205 个仍因上游 content_filter 或 max_tokens=4096 截断返回空文本，适配器按既有规则回退到首选项"
        "（EvalSafe 203 题，含 4 个完整 case；When2Call 2 题）。汇总中的 errors=0 不含这类解析回退；"
        "该 205 个回退会影响 thinking on 的准确率；若从 EvalSafe 去掉 203 个回退题做敏感性计算，"
        "则 overall 0.8771、argmax 87.26%（非正式口径）。",
        "公开参考：When2Call / BANKING77 / CLINC150 为 Jev Decision Index 0.4.1（Jev 1.14）；EvalSafe 为 Jev 1.13.0。"
        "JevBench 公开榜未收录 TypeSafe Jev 条目。官方列为 Jev Decision Index 的 Nemotron 3.5 Decision 8B 分数；"
        "EvalSafe 的 AA 83 是不同口径的组件分。",
        "Token 实测（完整 5 集单次运行，API usage，含格式重试，不含 pilot 与中止重跑）："
        "Qwen4 30,686,453 tokens（输入 30,613,423，其中缓存 17,850 + 输出 73,030；31,810 次调用）；"
        "DeepSeek V4.1 Flash thinking off 28,157,152 tokens（输入 28,093,544，其中缓存 10,370,304 + 输出 63,608；31,804 次调用）；"
        "DeepSeek V4.1 Flash thinking on 32,734,730 tokens（输入 29,318,491，其中缓存 11,340,283 + 输出 3,416,239，"
        "其中 reasoning 3,351,150；32,018 次调用 = 31,804 个问题组 + 214 次重试）。"
        "三者均低于 3 亿 token 预算。",
        "以上本机结果不是官方 Decision Index 提交；JEV 未在本机运行。Nemotron-3.5-Decision-8B、Strata+Qwen 与 OpenCode Go DeepSeek"
        "（thinking off/on）使用不同模型规模、量化与推理引擎，DeepSeek 为托管 API、部署细节未公开；"
        "thinking off/on 是同一模型的两种参数配置、均为单次运行；此表用于同题面方法对照，不是硬件隔离的架构消融实验。",
    ]

    payload = {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M"),
        "meta": "JEV / 官方分数为公开参考值，未在本机复现。",
        "systems": {
            "systemone": {
                "name": "Nemotron-3.5-Decision-8B",
                "role": "原生概率",
                "detail": "vLLM 0.36 nightly · BF16→在线 FP8 · 12K 上下文 · /v1/systemone",
            },
            "elephant": {
                "name": "Elephant-1 9B",
                "role": "原生概率",
                "detail": "Tusk 0.3.2 · INT8 W8A8 · 16K 上下文 · 本地 16GB",
            },
            "qwen": {
                "name": "Qwen4-35B-A3B on Strata",
                "role": "chat 适配 · one-hot",
                "detail": "Strata 0.2.28 · IQ3_M · thinking off · 单引擎槽 · 64K",
            },
            "deepseek": {
                "name": "DeepSeek V4.1 Flash 1214 on OpenCode Go (thinking off)",
                "role": "chat 适配 · one-hot",
                "detail": "OpenCode Go · thinking disabled · 1M 上下文 · c16",
            },
            "deepseek_thinking": {
                "name": "DeepSeek V4.1 Flash 1214 on OpenCode Go (thinking on)",
                "role": "chat 适配 · one-hot",
                "detail": "OpenCode Go · thinking enabled · effort default high · max_tokens 4096 · c16",
            },
        },
        "rows": rows,
        "notes": notes,
    }

    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    out = DOCS_DATA / "decision-evals.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit = {
        "generated_at": payload["generated_at"],
        "local": {
            "nemotron": {
                "when2call": {"accuracy": nemo_when["accuracy"], "n": nemo_when["n"]},
                "banking77": {
                    "accuracy": nemo_bank["accuracy"],
                    "macro_f1_all": nemo_bank["macro_f1_all"],
                    "n": nemo_bank["n"],
                },
                "clinc150": {
                    "accuracy": nemo_clinc["accuracy"],
                    "macro_f1_all": nemo_clinc["macro_f1_all"],
                    "n": nemo_clinc["n"],
                },
                "evalsafe": {
                    "overall_performance": nemo_safe["overall_performance"],
                    "by_kind": nemo_safe["by_kind"],
                    "n": nemo_safe["n"],
                    "selection_accuracy": nemo_safe_acc,
                },
                "jevbench": {
                    "coherence_overall": nemo_jev["overall"],
                    "base_accuracy": nemo_jev_acc,
                },
            },
            "elephant": {
                "when2call": {
                    "accuracy": elephant_when["accuracy"],
                    "n": elephant_when["n"],
                },
                "banking77": {
                    "accuracy": elephant_bank["accuracy"],
                    "macro_f1_all": elephant_bank["macro_f1_all"],
                    "n": elephant_bank["n"],
                },
                "clinc150": {
                    "accuracy": elephant_clinc["accuracy"],
                    "macro_f1_all": elephant_clinc["macro_f1_all"],
                    "n": elephant_clinc["n"],
                },
                "evalsafe": {
                    "overall_performance": elephant_safe["overall_performance"],
                    "by_kind": elephant_safe["by_kind"],
                    "n": elephant_safe["n"],
                    "selection_accuracy": elephant_safe_acc,
                },
                "jevbench": {
                    "coherence_overall": elephant_jev["overall"],
                    "base_accuracy": elephant_jev_acc,
                },
            },
            "qwen": {
                "when2call": {"accuracy": qwen_when["accuracy"], "n": qwen_when["n"]},
                "banking77": {
                    "accuracy": qwen_bank["accuracy"],
                    "macro_f1_all": qwen_bank["macro_f1_all"],
                    "n": qwen_bank["n"],
                },
                "clinc150": {
                    "accuracy": qwen_clinc["accuracy"],
                    "macro_f1_all": qwen_clinc["macro_f1_all"],
                    "n": qwen_clinc["n"],
                },
                "evalsafe": {
                    "overall_performance": qwen_safe["overall_performance"],
                    "by_kind": qwen_safe["by_kind"],
                    "n": qwen_safe["n"],
                    "selection_accuracy": qwen_safe_acc,
                },
                "jevbench": {
                    "coherence_overall": qwen_jev["overall"],
                    "base_accuracy": qwen_jev_acc,
                },
            },
            "deepseek": {
                "when2call": {
                    "accuracy": deepseek_when["accuracy"],
                    "n": deepseek_when["n"],
                },
                "banking77": {
                    "accuracy": deepseek_bank["accuracy"],
                    "macro_f1_all": deepseek_bank["macro_f1_all"],
                    "n": deepseek_bank["n"],
                },
                "clinc150": {
                    "accuracy": deepseek_clinc["accuracy"],
                    "macro_f1_all": deepseek_clinc["macro_f1_all"],
                    "n": deepseek_clinc["n"],
                },
                "evalsafe": {
                    "overall_performance": deepseek_safe["overall_performance"],
                    "by_kind": deepseek_safe["by_kind"],
                    "n": deepseek_safe["n"],
                    "selection_accuracy": deepseek_safe_acc,
                },
                "jevbench": {
                    "coherence_overall": deepseek_jev["overall"],
                    "base_accuracy": deepseek_jev_acc,
                },
            },
            "deepseek_thinking": {
                "when2call": {
                    "accuracy": deepseek_thinking_when["accuracy"],
                    "n": deepseek_thinking_when["n"],
                },
                "banking77": {
                    "accuracy": deepseek_thinking_bank["accuracy"],
                    "macro_f1_all": deepseek_thinking_bank["macro_f1_all"],
                    "n": deepseek_thinking_bank["n"],
                },
                "clinc150": {
                    "accuracy": deepseek_thinking_clinc["accuracy"],
                    "macro_f1_all": deepseek_thinking_clinc["macro_f1_all"],
                    "n": deepseek_thinking_clinc["n"],
                },
                "evalsafe": {
                    "overall_performance": deepseek_thinking_safe["overall_performance"],
                    "by_kind": deepseek_thinking_safe["by_kind"],
                    "n": deepseek_thinking_safe["n"],
                    "selection_accuracy": deepseek_thinking_safe_acc,
                },
                "jevbench": {
                    "coherence_overall": deepseek_thinking_jev["overall"],
                    "base_accuracy": deepseek_thinking_jev_acc,
                },
            },
        },
        "published": {
            "jev": JEV,
            "nemotron_official": NEMOTRON_OFFICIAL,
            "evalsafe_official_aa_component": 83,
            "jevbench_typeSafe_jev_published": None,
        },
    }
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    print("wrote", AUDIT)
    print("rows:", len(rows), "notes:", len(notes))


if __name__ == "__main__":
    main()
