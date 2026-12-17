# Strata+Qwen4 决策评测对照报告

- 日期：2026-12-17
- 目的：用同一组 5 个 decision 测试集，对照 **Nemotron-3.5-Decision-8B** 与
  **Qwen4-35B-A3B on Strata（普通聊天 LLM）**；结果汇总到评测页顶部。
- 网页入口：<http://localhost:8000/study/eval#decision-compare>；原理说明：
  <http://localhost:8000/study/systemone>。
- 页面数据快照：[`docs/data/decision-evals.json`](../../docs/data/decision-evals.json)
- 前置材料：[Qwen4/Strata 复现报告](REPRO_REPORT.md)、
  [Nemotron 部署与前一轮 5 集结果](../nemotron-decision/REPORT.md)。
- 后续加入的 OpenCode Go · DeepSeek V4.1 Flash 对照：
  [EVAL_REPORT](../opencode-go/EVAL_REPORT.md)（含 token 消耗/预算与全量结果）。
- DeepSeek thinking enabled 的完整重跑对照：
  [THINKING_EVAL_REPORT](../opencode-go/THINKING_EVAL_REPORT.md)。

## 1. 环境与配置

| 项目 | Nemotron-3.5-Decision-8B 侧 | Strata+Qwen 侧 |
|---|---|---|
| 模型 | NVIDIA-Nemotron-3.5-Decision-8B（8.49B，Ministral 3 dense + 双向注意力） | Qwen4-35B-A3B（Abiray 社区权重 Uncensored-abliterated-i1-IQ3_M，Qwen4 MoE） |
| 运行时 | 隔离环境 `/opt/venv-nemotron`：vLLM `0.36.0rc1.dev146+g5807f6957` | Strata v0.2.28，`strata-q4-lite` 0.1.76，MTP spec 2，单引擎槽 |
| 量化/显存 | BF16 权重加载时在线 `fp8_per_tensor`，12K 上下文，独立占用 16GB 卡 | IQ3_M 3-bit 打包 + 64K 上下文；与 Nemotron-3.5-Decision-8B 互斥使用 GPU |
| 服务形态 | `POST /v1/systemone`，typed `choice/noul/score`，原生选项概率 | `POST /v1/chat/completions`；另有一层 `/v1/systemone` 适配器（见 §2） |
| 生成设置 | 无自回归生成；默认精度布局，EvalSafe 等使用吞吐布局 | `thinking/effort=off`，`temperature=0`，`top_p=1.0`，`max_tokens=24`，无 few-shot |
| 对照方式 | 沿用本轮之前已完成的 5 集结果 | 本次用同一题面重新跑 5 集 |

硬件为 Windows 11 主机 + WSL2 Ubuntu 24.04，RTX 4070 Ti SUPER 16GB（Ada），主机
64GB DDR5、i7-14700KF。运行 Strata 前已停掉 vLLM Decision 实例以腾出显存；结束后恢复。

## 2. 同一题面如何落到普通聊天 LLM

`/v1/systemone` 的请求是一个 `state` 加一组 typed `questions`；普通 LLM 没有这个接口，因此本次
保留原评测 harness 和题面，只替换了“答题引擎”：

1. WSL 内的 `qwen_systemone_adapter.py` 在 `127.0.0.1:8004` 暴露与 vLLM 相同的
   `POST /v1/systemone` 形状，原有 `eval_when2call.py`、`eval_classification.py`、
   `eval_evalsafe_grouped.py` 和 JevBench 都无需修改。
2. 每个 typed question 都被拼成一条普通聊天选择题：system prompt 说明“只回选项编号”，
   user message 依次放 `STATE`、`QUESTION`、带编号的 `OPTIONS`。`choice` 保留原选项名和描述，
   `noul` 映射为 1=no / 2=yes，`score` 按等级顺序编号。模型被要求只输出一个编号。
3. 由于 WSL 无法直接访问 Windows 的 loopback 端口，适配器通过 WSL→Windows 进程间管道启动
   `win_strata_worker.py`（Windows Python），由后者请求 `127.0.0.1:18080/v1/chat/completions`。
   这是网络拓扑限制，不改变提示词或模型配置。
4. 一个 `/v1/systemone` 请求里的多个问题会依次变成多条 Qwen 解答；特别是 EvalSafe 按文档分组的
   50 个问题 case、JevBench 的多问题请求，都会被拆成逐题调用。共享 state 的读取因此显式地
   重复发生，等价于普通 chat 调用，不是 `/v1/systemone` 的打包 read。
5. Qwen 只返回一个离散标签。适配器把该选择编码为 one-hot 概率并写入 `/v1/systemone` 响应
   （choice/noul/score、confidence=1.0）。这是 **one-hot 回填**，不是 Qwen 原生的选项概率，
   所以 EvalSafe 的 `overall_performance`、JevBench 的 coherence 对 Qwen 来说不是校准质量指标；
   页面同时给出两种系统都可计算的硬标签准确率作为小字。
6. 编号解析失败时重试一次，再失败则选第一个选项并在调用日志中记 `parse_failure`；本次全量
   运行共有 6 次一次格式重试（EvalSafe 5 次、JevBench 1 次），均重试成功，没有最终
   `parse_failure` / fallback（见 §5 日志核验）。全量任务采用 `--concurrency 1`、单引擎槽。

## 3. 结果

全量运行结果（2026-12-17；Nemotron-3.5-Decision-8B 列为同一题面前一轮已完成的结果，本次不重跑）：

| 测评集 | 样本 | Nemotron-3.5-Decision-8B 本机 | Strata+Qwen 本机 | JEV 公开 | 官方参考 |
|---|---:|---:|---:|---:|---:|
| When2Call | 3,652 | 90.83% | 60.35% | 81.65%（Jev 1.14） | 91.48%（Nemotron 官方） |
| BANKING77 | 3,080 | macro-F1 89.23%；accuracy 89.29% | macro-F1 72.45%；accuracy 73.28% | 79.94%（Jev 1.14） | 91.53%（Nemotron 官方） |
| CLINC150+OOS | 5,500 | macro-F1 95.73%；accuracy 95.09% | macro-F1 79.34%；accuracy 79.11% | 90.28%（Jev 1.14） | 96.68%（Nemotron 官方） |
| EvalSafe O*NET | 7,500 | overall 0.8706；argmax accuracy 75.61% | overall 0.8058（one-hot）；argmax accuracy 74.60% | 0.9339（Jev 1.13.0） | AA 83（异口径组件分） |
| JevBench-mini | 240 cases / 1,248 requests | coherence 0.8579；base accuracy 91.80% | coherence 0.8480（one-hot）；base accuracy 86.74% | —（公开榜无 TypeSafe Jev 行） | — |

说明：

- When2Call、BANKING77、CLINC150、EvalSafe 的 Qwen 结果 `errors=0`（分别为 3,652 / 3,080 / 5,500 / 7,500 题；
  EvalSafe 150/150 cases 完成）。JevBench-mini 运行退出码 0，报告 `overall` 非空。
- When2Call 的 4 个选项为原题面答案；BANKING77（77 类）与 CLINC150+OOS（151 类）的选项为最小标签列表，
  不附类别描述（与 Nemotron-3.5-Decision-8B 前一轮请求一致）。
- EvalSafe 的 1−JSD / score 口径与 JevBench 的 coherence 依赖概率分布；Qwen 只有离散选择，适配层返回
  one-hot，因此这两集 Qwen 的主值只能理解为“把 one-hot 代入同一计分器”，不等价于 Qwen 的原生概率校准。
  页面同时给出可比的硬标签指标：EvalSafe argmax accuracy（noul 以 0.5 为阈值，choice/score 取分布 argmax）、
  JevBench base accuracy（仅统计已知 gold 的 base 题）。
- 公开 JEV / 官方分数均未在本机复现；When2Call、BANKING77、CLINC150 的 JEV 版本为 Jev 1.14
  （Jev Decision Index 0.4.1），EvalSafe 为 Jev 1.13.0。

本机耗时（同一台机器、先后运行；非受控速度对比）：

| 测评集 | Nemotron-3.5-Decision-8B 前一轮 | Strata+Qwen 本次 |
|---|---:|---:|
| When2Call | 423.3 s · c16 · 吞吐布局 | 1,645.3 s · c1 |
| BANKING77 | 610.1 s · c16 · 吞吐布局 | 1,274.6 s · c1 |
| CLINC150+OOS | 1,992.7 s · c16 · 吞吐布局 | 2,654.3 s · c1 |
| EvalSafe O*NET | 274.8 s · c8 · 按文档分组 | 4,240.2 s · c1 |
| JevBench-mini | 557.9 s · c1 · 精度布局 | 3,441.9 s · c1 |

Nemotron-3.5-Decision-8B 在 When2Call / BANKING77 / CLINC150 / EvalSafe 使用吞吐布局（EvalSafe 按文档把 50 个问题合并为
一组共享 state），本次 Qwen 适配器则是逐题、单槽。模型规模、量化、引擎与请求聚合同样不同。

**Qwen 全量 token 消耗**（取自适配器调用日志的 API usage，含 6 次格式重试对应的额外调用，不含 pilot）：
When2Call 3,231,655、BANKING77 2,333,104、CLINC150 6,292,957、EvalSafe 14,242,059、
JevBench-mini 4,586,678；**合计 30,686,453 tokens**（输入 30,613,423 + 输出 73,030；
JevBench 服务端缓存命中 17,850）。全量共 31,810 条模型调用记录（31,804 个题目级调用 + 6 次格式重试）；
pilot 等窗口外 172 次调用（162,355 tokens）不计入。

## 4. 解读与限制

1. **三个硬标签分类/动作任务上，本机 Qwen 基线明显低于 Nemotron-3.5-Decision-8B。**
   When2Call accuracy 90.83% vs 60.35%，BANKING77 macro-F1 89.23% vs 72.45%，
   CLINC150 macro-F1 95.73% vs 79.34%（差距约 16–30 个百分点）。这些任务的主指标都来自离散选择，
   不涉及 one-hot 概率校准，因此差距不是 one-hot 造成的。
2. **EvalSafe 的 argmax accuracy 两者接近（75.61% vs 74.60%），但概率口径分数差距明显
   （0.8706 vs 0.8058 one-hot）。** 这说明 EvalSafe 的 1−JSD 目标奖励有软概率分布的预测；
   把 Qwen 的确定选择变成 one-hot 会受罚。Qwen 的 0.8058 不能读成“Qwen 的校准质量”或作为
   Qwen 概率头能力的上限。
3. **JevBench 的 coherence 接近（0.8579 vs 0.8480），base accuracy 差约 5.1 个百分点
   （91.80% vs 86.74%）。** JevBench 的 coherence 对一个确定性的 one-hot 系统同样可以给出高分
   （它衡量的是关系一致性），但概率头口径仍不宜与 Nemotron-3.5-Decision-8B 的原生分布直接比较。
4. **与 JEV 公开值的关系：** 三个分类/动作任务上 Nemotron-3.5-Decision-8B 本机高于 JEV 1.14 公开值，Qwen 本机低于 JEV；
   EvalSafe 的 JEV 1.13.0（0.9339）高于两边本机分数。JevBench 公开榜没有 TypeSafe Jev 行，JevBench-mini
   的对照只能看本机/参考基线；EvalSafe 的 AA 83 为不同口径组件分。JEV 未在本机运行。
5. **基线的条件限制很强（不要过度外推）：** 本次 Qwen 是本地 IQ3_M 社区 uncensored 权重、thinking off、
   无 few-shot、temperature 0、单引擎槽的一次低成本聊天基线；BANKING77 / CLINC150 还是最小选项标签列表。
   它既不是官方 Decision Index 提交，也不是 Qwen 家族在充分提示/更高精度/开启思考时的上限。
   两边的模型规模（8.49B dense vs 35B-A3B MoE）、量化、引擎、布局和并发都不同；本报告是“同一题面
   评测 + 同一计分器的系统级对照”，不是隔离模型架构的因果实验。
6. **为什么 Nemotron-3.5-Decision-8B 快：** 本机该模型是原生决策模型 + one read 直接 readout，不生成逐 token 文本；
   EvalSafe 的按文档分组还能共享 state。页面 `/study/systemone` 用时间线、公式和机制逐项解释了这部分。
   上表耗时只作部署观察，不能用来计算“同模型换引擎”的加速比。

## 5. 复现与产物

- 适配器：`bench/qwen4-strata/scripts/qwen_systemone_adapter.py`
  （Windows 侧 helper：`win_strata_worker.py`）
- 全量运行：`bench/qwen4-strata/scripts/run_qwen_decision_evals.sh all`
- 结果：`bench/nemotron-decision/results/` 下的
  `when2call/qwen-strata`、`banking77/qwen-strata-min`、`clinc150/qwen-strata-min`、
  `evalsafe/qwen-strata-grouped`、`jevbench-mini-qwen`（各目录含 summary 与原始预测/报告）。
- 运行日志：`bench/qwen4-strata/results/eval-logs/`；适配器调用日志：
  `bench/qwen4-strata/logs/qwen-adapter-calls.jsonl`。
- 评测页数据生成：`bench/qwen4-strata/scripts/build_decision_eval_json.py`；生成
  `docs/data/decision-evals.json` 和 `bench/qwen4-strata/results/decision-evaluation-audit.json`。
- 启动顺序：停掉 vLLM Decision → 按 `REPRO_REPORT.md` 用 64K 配置启动 Strata/Qwen4 →
  在 WSL 启动适配器 → 运行上面的 shell 脚本 → 生成页面数据 → 恢复服务。
- 复跑 JevBench 时需使用独立 `JEVBENCH_OUT`，避免复用旧 cache；`run_jevbench.py` 支持
  `DECISION_ENDPOINT`、`DECISION_MODEL`、`JEVBENCH_*` 环境变量。

核验记录（生成页面前检查）：

- Qwen 五次汇总均存在且完整：when2call n=3652、banking77 n=3080、clinc150 n=5500、
  evalsafe n=7500（cases_ok=150）；四集 errors=0；JevBench-mini 退出码 0、overall=0.8479901960。
- 适配器全量调用日志 `bench/qwen4-strata/logs/qwen-adapter-calls.jsonl` 中最终 `parse_failure`
  计数为 0、`ok=false` 为 0；`attempt=1`（解析重试）6 次（EvalSafe 5、JevBench 1），均在重试后成功。
  调用日志只统计调用记录；第 3 节 token 合计按 31,810 条调用记录的 usage 相加。
- 从 11:04 启动到 14:45 结束，五个任务全量串行总耗时约 3 小时 41 分。

## 6. 结论

- Nemotron-3.5-Decision-8B 侧在本次全部五个主指标上均高于本机 Strata+Qwen 基线（分类/动作与两集概率口径；
  EvalSafe/JevBench 的公平硬标签指标也略高）。这不是官方榜单成绩，也不能归因于单一因素。
- 这次对照同时暴露了指标语义：对 Qwen 的离散输出使用 one-hot，会放大 EvalSafe 这类概率一致性指标的差距；
  JevBench coherence 则对 one-hot 的输出仍较宽容。因此评测页对 EvalSafe/JevBench 同时给出概率主值与
  可比的硬标签准确率，并标注 `one-hot`。
- 对“Nemotron-3.5-Decision-8B 为什么快”，实现层面的答案是：把“生成答案文本”换成“一次 read + readout 打分”，
  再加上原生双向读取、单 pass per read 和可选的 shared-state packed read。系统级数字还受模型尺寸、
  量化、引擎与并发共同影响；本报告不把它们混为单一架构结论。
- 评测页展示：`http://localhost:8000/study/eval#decision-compare`；原理页：
  `http://localhost:8000/study/systemone`；页面数据：
  `docs/data/decision-evals.json`（由上述结果生成，包含 5 行与口径脚注）。
