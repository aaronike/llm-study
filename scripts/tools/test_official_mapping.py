#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""官方分口径 / tokenizer 预设的回归测试（纯函数，不占 GPU、不产生 run）。

背景：0.8B 与 Nemotron 各有自己的 model card，`official_scores_extra.json` 里只收录了
它们各自发布过的任务。早先的实现对"card 里没列的任务"会回退成 **Qwen3.5-9B 的官方分**，
于是页面上出现了 0.8B IFEval Δ−17.5、Nemotron MMLU-Redux Δ−28.56 这类无意义差值。

本测试锁定修复后的语义：
  * 模型有专属 card → 只认 card；card 没列的任务 → (None, None)，绝不回落 9B；
  * 模型没有专属 card（9B 本体）→ 用 catalog 里的 9B 官方分；
  * 两条调用路径（写 run 的 `_official_for`、总览的 `official_for_overview`）口径一致；
  * tokenizer 一律解析到**本地路径**，且端口被别的模型占用时不盲用预设。

用法（仓库根目录）：
    python3 scripts/tools/test_official_mapping.py     # 全部通过退出码 0
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))        # scripts/tools
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))       # 仓库根
SERVER_DIR = os.path.join(REPO_ROOT, "server")
sys.path.insert(0, SERVER_DIR)

import eval_server as E  # noqa: E402

FAILS = []


def check(label, got, want):
    ok = got == want
    print(("  OK   " if ok else "  FAIL ") + f"{label}: got={got!r} want={want!r}")
    if not ok:
        FAILS.append(label)


def main():
    print("[1] official_overrides_for_model 的 None 语义（= 该模型没有专属 card）")
    check("9B -> None", E.official_overrides_for_model("qwen3.5-9b"), None)
    check("未知模型 -> None", E.official_overrides_for_model("some-unknown-model"), None)
    o08 = E.official_overrides_for_model("qwen3.5-0.8b")
    onem = E.official_overrides_for_model("nemotron-3.5-bolt-e2b")
    check("0.8B 有 card（dict）", isinstance(o08, dict), True)
    check("Nemotron 有 card（dict）", isinstance(onem, dict), True)

    print("[2] _official_for：有 card 时严格，不回落 9B")
    cat_ceval = E.catalog_for_task("ceval-valid")
    cat_ifeval = E.catalog_for_task("ifeval")
    cat_redux = E.catalog_for_task("mmlu_redux_generative")
    check("0.8B C-Eval", E._official_for("ceval-valid", cat_ceval, o08), (46.4, "Qwen3.5-0.8B"))
    check("0.8B MMLU-Pro", E._official_for("mmlu_pro", E.catalog_for_task("mmlu_pro"), o08)[0], 29.7)
    check("0.8B IFEval（card 未列）", E._official_for("ifeval", cat_ifeval, o08), (None, None))
    check("0.8B MMLU-Redux（card 未列）", E._official_for("mmlu_redux_generative", cat_redux, o08), (None, None))
    check("Nemotron C-Eval（card 写 null）",
          E._official_for("ceval-valid", cat_ceval, onem), (None, "Nemotron-3.5-Bolt-E2B"))
    check("Nemotron MMLU-Redux（card 未列）",
          E._official_for("mmlu_redux_generative", cat_redux, onem), (None, None))

    print("[3] _official_for：无 card（9B）仍用 catalog 官方分")
    check("9B C-Eval", E._official_for("ceval-valid", cat_ceval, None), (88.2, "Qwen3.5-9B"))
    check("9B MMLU-Pro", E._official_for("mmlu_pro", E.catalog_for_task("mmlu_pro"), None)[0], 82.5)
    check("9B IFEval", E._official_for("ifeval", cat_ifeval, None)[0], 91.5)

    print("[4] official_for_overview 与 _official_for 口径一致")
    check("0.8B C-Eval", E.official_for_overview("qwen3.5-0.8b", "ceval-valid"), (46.4, "Qwen3.5-0.8B"))
    check("0.8B IFEval", E.official_for_overview("qwen3.5-0.8b", "ifeval"), (None, None))
    check("Nemotron C-Eval", E.official_for_overview("nemotron-3.5-bolt-e2b", "ceval-valid"),
          (None, "Nemotron-3.5-Bolt-E2B"))
    check("Nemotron IFEval", E.official_for_overview("nemotron-3.5-bolt-e2b", "ifeval"), (None, None))
    check("9B C-Eval", E.official_for_overview("qwen3.5-9b", "ceval-valid"), (88.2, "Qwen3.5-9B"))

    print("[5] tokenizer 预设解析（一律本地路径）")
    check("8002 -> 本地 0.8B", E.resolve_tokenizer("http://127.0.0.1:8002/v1", "qwen3.5-0.8b"),
          "/models/Qwen3.5-0.8B")
    check("8003 -> Nemotron 本地", E.resolve_tokenizer("http://127.0.0.1:8003/v1", "nemotron-3.5-bolt-e2b"),
          "/models/Nemotron-3.5-Bolt-E2B-BF16")
    check("8001 -> 9B 本地", E.resolve_tokenizer("http://127.0.0.1:8001/v1", "qwen3.5-9b"),
          "/models/Qwen3.5-9B")
    check("端口被复用（8002 报别的模型）时不盲用预设",
          E.resolve_tokenizer("http://127.0.0.1:8002/v1", "totally-different-model"), None)

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}: {FAILS}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
