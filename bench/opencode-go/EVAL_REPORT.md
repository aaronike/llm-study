# OpenCode Go · DeepSeek V4.1 Flash 决策评测与 Token 预算

- 日期：2026-12-17
- 目标：用与 Nemotron-3.5-Decision-8B / Strata+Qwen 相同的 5 个 decision 测试集，通过用户提供的
  OpenCode Go 套餐运行 `deepseek-v4.1-flash`，对比开源 SOTA 聊天模型，并核对 token 消耗是否低于 3 亿。
- 评测页：<http://localhost:8000/study/eval#decision-compare>
- 数据快照：[`docs/data/decision-evals.json`](../../docs/data/decision-evals.json)
- 相关报告：[Nemotron-3.5-Decision-8B 部署与 5 集对照](../nemotron-decision/REPORT.md)、
  [Strata+Qwen 对照](../qwen4-strata/EVAL_REPORT.md)。
  本报告记录 **thinking disabled** 的全量运行；后续 **thinking enabled（默认 effort high）**
  的完整重跑见 [THINKING_EVAL_REPORT.md](THINKING_EVAL_REPORT.md)。

## 1. Token 结论与预算

**5 个测试集全量跑完，远低于 3 亿 token，实际可以跑。**

本次的干净全量运行（不含预跑探针、不含一次中止的 JevBench 重试）：

| 模型 | 调用记录 | 输入 tokens | 其中缓存读取 | 输出 tokens | 合计 tokens |
|---|---:|---:|---:|---:|---:|
| Strata+Qwen4 基线 | 31,810 | 30,613,423 | 17,850 | 73,030 | **30,686,453** |
| OpenCode Go · DeepSeek V4.1 Flash | 31,804 | 28,093,544 | 10,370,304 | 63,608 | **28,157,152** |

- 两个基线都低于 300,000,000 token 上限：Qwen 约为预算的 10.2%，DeepSeek 约为 9.4%。
- Qwen 列含 6 次格式重试；DeepSeek 列没有格式重试。两边的 pilot / pre-run 都不在上表内。
- 分测试集：

| 评测集 | Strata+Qwen4 | DeepSeek V4.1 Flash |
|---|---:|---:|
| When2Call | 3,231,655 | 3,265,621 |
| BANKING77 | 2,333,104 | 2,287,681 |
| CLINC150+OOS | 6,292,957 | 5,439,914 |
| EvalSafe O*NET | 14,242,059 | 12,972,354 |
| JevBench-mini | 4,586,678 | 4,191,582 |
| **合计** | **30,686,453** | **28,157,152** |

其他记录：

- Qwen 全量窗口之外有 172 次、共 162,355 tokens 的 pilot；DeepSeek 的干净运行之外有 33 次 pre-run
  （4,712 tokens），以及一次中止的 JevBench 尝试（498 次调用、163,017 tokens）。这些均未计入上表。
- DeepSeek 一次干净运行从第一次 When2Call 调用到最终 JevBench 结束约 1 小时 38 分（含修复
  JevBench 并发配置的间隔和一次额外的 JevBench 重试）；总逻辑调用量为 31,804 次，并发 16。
- OpenCode Go `/v1/usage` 在运行前后返回：rolling 1% → 30%、weekly 9% → 21%、monthly 9% → 15%，
  状态均为 `ok`。完整运行未触发 5 小时/周/月用量限制。
- 预算保护：适配器 `--max-total-tokens` 默认 300,000,000；本次远未触发。

## 2. OpenCode Go 接口与模型

从 `https://opencode.ai/inference/go/v1/models` 核对的模型条目：

| 项目 | 值 |
|---|---|
| API model ID | `deepseek-v4.1-flash` |
| 展示名 / 构建 | DeepSeek V4.1 Flash 1214，canonical `deepseek/deepseek-v4.1-flash-1214`，release 2026-12-14 |
| 权重属性 | `open_weights: true`；输入文本/图片，输出文本 |
| 上下文 / 最大输出 | 模型列表标注 1,000,000 / 384,000 |
| Chat Completions base | `https://opencode.ai/inference/go/openai/v1` |
| 本次 endpoint | `https://opencode.ai/inference/go/openai/v1/chat/completions` |
| Reasoning | `thinking.type=disabled`（探测验证 `reasoning_tokens=0`；默认是开启且 effort 默认 high） |
| 价格（API 返回的列表价） | 输入 $0.15/M，缓存读取 $0.003/M，输出 $0.60/M；部分工作日 UTC 时段有 2× multiplier |
| Go 返回的用量字段 | `usage.opencode.allowance`、`usage.opencode.list_cost`、input/output/reasoning/cache_read |

本次 Go 套餐用量按 API 返回字段汇总：`allowance` $3.2733、`list_cost` $5.4555（完整 5 集）。
这些是 OpenCode Go 的计费/额度口径，不是用户另行支付的现金金额。

## 3. 适配器与运行配置

为了保持“同一题面”和与 Qwen 结果可比，DeepSeek 适配器直接复用了 Qwen 适配器的
`_option_plan` / `_render_messages` / `_parse_reply` 和 `Processor` 逻辑：

- `bench/opencode-go/scripts/deepseek_systemone_adapter.py`：WSL 中监听 `127.0.0.1:8005`，
  提供 `POST /v1/systemone`、`GET /health`、`GET /v1/models`、`GET /usage`。
- 只替换 worker：不再经 Windows helper 调用 Strata，而是并发调用 OpenCode Go 的 Chat Completions。
- 每个 typed question 变成一条普通聊天选项题：system prompt 提示只输出选项编号，user message
  放 STATE、QUESTION、编号 OPTIONS。一个 `/v1/systemone` 请求里的多个问题依然逐题调用。
- 参数：`thinking.type=disabled`、`temperature=0`、`top_p=1.0`、`max_tokens=24`、无 few-shot；
  模型只回一个离散选项，适配器把它填成 one-hot 概率（与 Qwen 同样的概率口径限制）。
- API key 由本地文件读取，不写入仓库、不写入 adapter 日志；运行结束后临时 key 文件已删除。
- 适配器内置 HTTP 429/5xx/网络错误重试和 300M token 硬预算保护；本次完整运行
  `failed_requests=0`、`reasoning_tokens=0`。

**JevBench 并发修复：** JevBench 的 `SystemOneHTTP` 默认 `per_replica=1`，它用队列限制后端
并发；只设置 `JevBench.evaluate(concurrency=16)` 并不会让单 URL 后端真正并发。
本次先发现并中止了一次被串行化的 JevBench 尝试（498 次 API 调用、163,017 tokens），
然后给 `bench/nemotron-decision/tools/run_jevbench.py` 增加 `JEVBENCH_PER_REPLICA`
（默认等于 `JEVBENCH_CONCURRENCY`）并传入 `jb.systemone(..., per_replica=...)`，
以 `per_replica=16` 从头重跑 JevBench。最终干净运行的 JevBench 约 33 分钟，
`summary.json` 记录 `concurrency=16`、`per_replica=16`。

## 4. 全量结果

五集全量、无错误（when2call / banking77 / clinc150 / evalsafe 的 `errors=0`，
JevBench 结果 `errors=[]`、`truncated_by_budget=false`）：

| 测评集 | Nemotron-3.5-Decision-8B 本机 | Strata+Qwen 本机 | DeepSeek V4.1 Flash 本机 | JEV 公开 | 官方参考 |
|---|---:|---:|---:|---:|---:|
| When2Call | 90.83% | 60.35% | 67.50% | 81.65%（Jev 1.14） | 91.48%（Nemotron 官方） |
| BANKING77 | macro-F1 89.23%；acc 89.29% | macro-F1 72.45%；acc 73.28% | macro-F1 76.77%；acc 77.79% | 79.94%（Jev 1.14） | 91.53%（Nemotron 官方） |
| CLINC150+OOS | macro-F1 95.73%；acc 95.09% | macro-F1 79.34%；acc 79.11% | macro-F1 88.19%；acc 87.51% | 90.28%（Jev 1.14） | 96.68%（Nemotron 官方） |
| EvalSafe O*NET | overall 0.8706；argmax acc 75.61% | overall 0.8058（one-hot）；argmax acc 74.60% | overall 0.8411（one-hot）；argmax acc 80.07% | 0.9339（Jev 1.13.0） | AA 83（异口径组件分） |
| JevBench-mini | coherence 0.8579；base acc 91.80% | coherence 0.8480（one-hot）；base acc 86.74% | coherence 0.8800（one-hot）；base acc 90.87% | —（公开榜无 TypeSafe Jev 行） | — |

补充：

- DeepSeek EvalSafe 的 argmax accuracy 为 80.07%（6,005/7,500），高于 Nemotron-3.5-Decision-8B 的 75.61%
  和 Qwen 的 74.60%；但其 one-hot 概率主值 0.8411 仍低于 Nemotron-3.5-Decision-8B 原生概率主值 0.8706。
- DeepSeek JevBench 的 base accuracy 为 90.87%（n=1,938 已知 gold），与 Nemotron-3.5-Decision-8B 的 91.80%
  接近；其 coherence 0.8800 高于 Nemotron-3.5-Decision-8B 的 0.8579。
- DeepSeek 的 JevBench by type base accuracy：choice 93.98%、noul 99.13%、score 43.70%。
- Qwen 基线使用本地 IQ3_M 社区 uncensored 权重；DeepSeek 使用 OpenCode Go 托管服务，
  两者的量化和服务端实现不可直接等同。

本机耗时（同一台主机，DeepSeek 为托管 API；并发/布局不同，非受控速度对比）：

| 测评集 | Nemotron-3.5-Decision-8B 前一轮 | Strata+Qwen 前一轮 | DeepSeek 本次 |
|---|---:|---:|---:|
| When2Call | 423.3 s · c16 | 1,645.3 s · c1 | 503.4 s · c16 |
| BANKING77 | 610.1 s · c16 | 1,274.6 s · c1 | 418.9 s · c16 |
| CLINC150+OOS | 1,992.7 s · c16 | 2,654.3 s · c1 | 844.8 s · c16 |
| EvalSafe O*NET | 274.8 s · c8（分组） | 4,240.2 s · c1 | 1,188.8 s · c16（分组） |
| JevBench-mini | 557.9 s · c1 | 3,441.9 s · c1 | 1,987.3 s · c16 + per_replica 16 |

## 5. 解读与限制

1. **DeepSeek 是本机更强的开源聊天基线，但没有在所有维度超过专用决策模型。**
   DeepSeek 在五个主指标上都高于本机 Strata+Qwen；相对 Nemotron-3.5-Decision-8B，它在 When2Call、
   BANKING77、CLINC150、EvalSafe overall 四个主指标上较低，但在 JevBench coherence 上更高。
   EvalSafe 硬标签 argmax accuracy（80.07%）也是三者最高。JevBench base accuracy 与
   Nemotron-3.5-Decision-8B 接近。
2. **概率口径必须分开看。** DeepSeek 和 Qwen 都只能产生离散选择，EvalSafe/JevBench 的
    primary 是 one-hot 代入同一计分器的结果；不能把它理解为原生概率校准。Nemotron-3.5-Decision-8B
   的 EvalSafe overall 优势（0.8706 vs DeepSeek 0.8411）与 DeepSeek 的 argmax accuracy
   优势同时存在，恰好说明两者衡量的东西不同。
3. **这是“同一题面、零样本、thinking disabled”的聊天基线。** DeepSeek 默认
   thinking 是开启的；本次关闭 thinking 以匹配 Qwen 的低成本基线并控制 token 消耗。
   更充分的提示、few-shot 或 thinking-enabled 设置可能提高聊天模型分数，但会改变
    与 Nemotron-3.5-Decision-8B 的对照条件和 token 预算。
4. **JEV / 官方分数仍是公开参考，不是本机复现。** DeepSeek 本机四个有 JEV 公开值的任务
   都低于 JEV 1.14/1.13；JevBench 公开榜无 TypeSafe Jev 条目。EvalSafe 的 AA 83 是
   不同口径组件分。
5. **模型规模、量化、引擎、并发和托管供应商都不同。** Nemotron-3.5-Decision-8B 为 8.49B 原生决策模型
   本地 FP8；Qwen 为本地 3-bit 35B-A3B MoE；DeepSeek 为 OpenCode Go 托管 API，
   底层量化与部署未公开。本表是系统级同题面方法对照，不是硬件隔离的架构消融实验。

## 6. 复现与文件

- API 文档：[OpenCode Go](https://opencode.ai/docs/console/go/)、
  [Harness Base URLs](https://opencode.ai/docs/console/harnesses/)、
  [DeepSeek thinking mode 参数](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)。
  模型/价格以运行时 `https://opencode.ai/inference/go/v1/models` 返回为准。
- 适配器：`bench/opencode-go/scripts/deepseek_systemone_adapter.py`。
- 全量 runner：`bench/opencode-go/scripts/run_deepseek_decision_evals.sh`。
- Token 汇总：`bench/opencode-go/scripts/summarize_token_usage.py`；
  输出 `bench/opencode-go/results/deepseek5-token-usage.json`。
- 运行日志：`bench/opencode-go/results/eval-logs/`；调用日志：
  `bench/opencode-go/logs/deepseek-adapter-calls.jsonl`。
- 结果目录（相对 `bench/nemotron-decision/results/`）：
  `when2call/deepseek-v4.1-flash`、`banking77/deepseek-v4.1-flash-min`、
  `clinc150/deepseek-v4.1-flash-min`、`evalsafe/deepseek-v4.1-flash-grouped`、
  `jevbench-mini-deepseek`。
- 中止的 JevBench 缓存/日志：`bench/opencode-go/results/jevbench-mini-deepseek-aborted-1725/`、
  `bench/opencode-go/results/eval-logs/jevbench.aborted-1725.log`；
  其 163,017 tokens 单独记录，不计入最终全量数字。
- 评测页数据生成：`bench/qwen4-strata/scripts/build_decision_eval_json.py`
  → `docs/data/decision-evals.json`；审计：
  `bench/qwen4-strata/results/decision-evaluation-audit.json`。
- 复跑顺序：启动 OpenCode Go 适配器（端口 8005、API key 文件、call log、300M budget）→
  `DEEPSEEK_CONCURRENCY=16 bash bench/opencode-go/scripts/run_deepseek_decision_evals.sh all` →
  token 汇总 → 生成页面数据。runner 依赖 `run_jevbench.py` 的 `JEVBENCH_PER_REPLICA` 支持。
- 本次结束后 DeepSeek 适配器已停止，临时 API key 文件已删除；决策模型服务/网关/chat/eval
  服务保持在线。
