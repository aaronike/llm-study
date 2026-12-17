# Nemotron 3.5 Decision 8B 本机部署与 Decision 测评

> 实验环境：Windows 11 + WSL2 Ubuntu 24.04，单卡 RTX 4070 Ti SUPER（16 GB，Ada sm_89）。  
> 本报告区分三类数字：**本机实测**、**TypeSafe Jev（JEV）公开分数**、**NVIDIA/榜单官方分数**；后两类均未在本机复现。
>
> 后续同一 5 集的 Strata+Qwen 与 OpenCode Go DeepSeek 对照基线见
> [EVAL_REPORT](../qwen4-strata/EVAL_REPORT.md)、[DeepSeek thinking-off 报告](../opencode-go/EVAL_REPORT.md)
> 与 [thinking-on 报告](../opencode-go/THINKING_EVAL_REPORT.md)；
> 评测页 <http://localhost:8000/study/eval#decision-compare>。

## 1. 部署结果

### 1.1 模型与运行配置

| 项目 | 实际值 |
|---|---|
| 模型 | [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)，revision `23d5cfcfa6df559b92b1d4be81c7d980055f829e` |
| 参数量 / 架构 | 8.49B；Ministral 3 dense Transformer + 双向注意力，决策读头 |
| 许可证 | OpenMDW-1.1 |
| 权重 | 4 个 safetensors shard，合计 16,996,221,276 字节（约 15.83 GiB） |
| 原生上下文 | 131,072 token |
| 本机运行时 | 隔离环境 `/opt/venv-nemotron`，vLLM `0.36.0rc1.dev146+g5807f6957`（nightly，commit `5807f6957`）；Python 3.12.3，torch 2.14.0+cu130，transformers 5.25.1 |
| 本机量化 | BF16 权重加载时在线 `fp8_per_tensor`（136 个线性层；embed_tokens / lm_head 保持 BF16） |
| 本机上下文 | `max_model_len=12288`、`max_num_batched_tokens=12288`（受 16GB 显存限制，非模型原生 128K） |
| 显存 | vLLM 报告模型加载 9.03 GiB；脚本启动后空闲时整卡约 13,099 MiB 已用 / 2,963 MiB 空闲（含 WSL 其它占用）；全量评测高负载时约 15,060 MiB 已用 / 1,002 MiB 空闲（12K 上下文、`gpu_memory_utilization=0.80`） |
| 服务端口 | `8004`（注册名 `nemotron-3.5-decision-8b`；网关 `:8000` 按模型名代理） |
| API | `POST /v1/systemone`（不是 chat completions）；默认布局 `state_sees_own_question`（精度布局），单请求可传 `"read_kwargs":{"decision_attention_layout":"state_sees_no_questions"}` 使用 packed read（吞吐布局） |
| 启停 | `bash scripts/start-model.sh nemotron-3.5-decision-8b` / `bash scripts/stop-model.sh nemotron-3.5-decision-8b` |

### 1.2 为什么不是官方 BF16 / NVFP4 部署

- 官方 BF16 权重约 17 GB，加上推理开销无法放进 16 GB 卡（本机空闲显存约 13.6 GB）。
- 官方 NVFP4 版本的原生 FP4 执行要求 NVIDIA Blackwell；本机是 Ada（sm_89），不适用。
- 因此采用 **BF16 权重 + vLLM 在线 FP8（W8A8 per-tensor）** 的本地折中方案；这不是 NVIDIA 官方列出的部署配置，精度/分数可能与官方 NVFP4 结果有差异。
- 需要兼容 `NemotronForDecision` 的新 vLLM 构建；基础 `/opt/venv` 的 vLLM 0.35.0 无此架构，故单独安装 nightly 到 `/opt/venv-nemotron`，未改动基础环境。安装脚本：[`bench/nemotron-decision/tools/setup_vllm_nightly.sh`](tools/setup_vllm_nightly.sh)。

### 1.3 已验证事项

- `GET http://127.0.0.1:8004/v1/models` 返回 `nemotron-3.5-decision-8b`，`max_model_len=12288`；`/v1/systemone` 冒烟请求返回选项、概率与 confidence（例如 `choice` / `noul` / `score` 三类问题）。
- 已写入 `server/model_registry.json`；网关热加载后 `/v1/models` 与 `/study/api/models` 能看到新模型；`scripts/start-model.sh` 已支持每模型 `vllm_bin` 字段。
- 已用项目脚本完成一次完整的 stop → start 循环：`scripts/stop-model.sh` 能停止并释放显存；`scripts/start-model.sh nemotron-3.5-decision-8b` 约 25–30 秒 ready；经网关 `POST http://127.0.0.1:8000/v1/systemone` 返回 HTTP 200，响应与直连 `:8004` 一致。当前实例由 `start-model.sh` 后台托管，日志在 `data/logs/model-nemotron-3.5-decision-8b.log`。
- 运行该模型时显存为独占；启动前需停掉 Qwen / Nemotron-E2B 等其它实例。

## 2. 测评集、口径与 JEV 基准

选择 5 个 decision 相关公开测评集，全部包含可复现的数据：

| # | 测评集 | 数据 / 版本 | 样本 | 本机口径 | JEV 公开对照 |
|---|---|---|---|---|---|
| 1 | **JevBench-mini** | `JevBench/jevbench`，`jevbench` pip 包 0.1.0 | 1,248 请求 / 240 cases / 50 relations | 官方包直接跑；coherence overall；精度布局、单并发、8K 上下文 | JevBench 公开榜单未收录 TypeSafe Jev；有 uniform / Open-Jev-9B 等参考基线 |
| 2 | **When2Call** | `nvidia/When2Call`，`mcq` test | 3,652 | 本地渲染：`state={user_request,available_tools}`，4 选 1；accuracy | Jev Decision Index 0.4.1：JEV 1.14 = 81.65%；Nemotron 官方 = 91.48% |
| 3 | **BANKING77** | `PolyAI/banking77` test | 3,080 | 77 选 1 意图分类；macro-F1；吞吐布局、最小选项描述 | Jev Decision Index 0.4.1：JEV 1.14 = 79.94%；Nemotron 官方 = 91.53% |
| 4 | **CLINC150+OOS** | `clinc/clinc_oos` `plus` test | 5,500 | 151 选 1（150 意图 + OOS）；macro-F1；吞吐布局、最小选项描述 | Jev Decision Index 0.4.1：JEV 1.14 = 90.28%；Nemotron 官方 = 96.68% |
| 5 | **EvalSafe O*NET** | `typesafeAI/evalsafe-onet` | 150 文档 / 7,500 题 | 官方共识目标；noul/choice = 1−JSD(base 2)，score = 1−|均值误差|/range；三类等权平均；按文档分组共享 state，吞吐布局 | 数据集发布：Jev 1.13.0 = 93.386%；Nemotron 的 AA EvalSafe-O*NET-AA 为 83 分（不同口径/适配） |

口径说明：

- 1、5 使用数据集/官方包自带指标；2、3、4 使用本地编写的 System One prompt 适配（不是官方 Decision Index runner 的逐字 prompt），因此本机数值不能当作官方榜单提交结果。
- 官方 Jev Decision Index 0.4.1 的 Nemotron 分数使用 **NVFP4、吞吐布局、RTX PRO 6000**；JEV 分数来自 JEV API 跑同一公开套件。本机使用在线 FP8、12K 上下文和 16GB Ada，其中 2–4 用吞吐布局对齐官方，JevBench 使用默认精度布局。
- EvalSafe 的共识目标、JSD 公式和 score agreement 已在 JEV 的 7,500 条 run_results 上复算核对（逐题结果与数据集一致）。
- JEV 有两个版本出现在这里：EvalSafe 数据快照使用 `jev-1.13.0`；Decision Index 使用 `Jev 1.14`。JevBench 是另一个独立基准，公开榜单没有 TypeSafe Jev 行。
- 名称说明：“JevBench”存在多个同名项目。本报告运行的是 [`JevBench/jevbench`](https://huggingface.co/datasets/JevBench/jevbench) 的 metamorphic coherence 基准（pip 包 `jevbench==0.1.0`），不是 Benchmark Heaven 的托管决策模型榜单；后者是另一个独立项目。TypeSafe Jev 的公开跑分取自上表所列的 Jev Decision Index 与 EvalSafe 数据。

## 3. 本机实测结果

| 测评集 | 指标 | 本机实测 | JEV 公开分数 | Nemotron 官方分数 | 说明 |
|---|---|---:|---:|---:|---|
| **JevBench-mini** | coherence overall (0–1) | **0.8579** | —（公开 `leaderboard.jsonl` 无 TypeSafe Jev 行） | — | 1,248 requests / 240 cases；精度布局、并发 1、8K；557.9s。参考模型：Open-Jev-9B 0.8385，Uniform 0.8941 |
| **When2Call** | accuracy | **0.9083** (3317/3652) | 0.8165 (Jev 1.14) | 0.9148 (Jev DI 0.4.1) | 覆盖 3652/3652，0 错误；本地 prompt 适配，吞吐布局，并发 16 |
| **BANKING77** | macro-F1 | **0.8923** (accuracy 0.8929) | 0.7994 (Jev 1.14) | 0.9153 (Jev DI 0.4.1) | 3,080 测试集，77 选 1；覆盖 3080/3080，0 错误；吞吐布局、最小选项描述，并发 16 |
| **CLINC150+OOS** | macro-F1 | **0.9573** (accuracy 0.9509) | 0.9028 (Jev 1.14) | 0.9668 (Jev DI 0.4.1) | 5,500 测试集，151 选 1；覆盖 5500/5500，0 错误；吞吐布局、最小选项描述，并发 16 |
| **EvalSafe O*NET** | overall_performance | **0.8706** | 0.9339 (Jev 1.13.0) | AA EvalSafe-O*NET-AA 83 分（不同口径） | 150 docs / 7,500 题；覆盖 7,500/7,500；按文档分组共享 state，吞吐布局，并发 8；274.8s |

EvalSafe 分项（本机 vs JEV 1.13.0）：

| 题型 | 本机 | JEV 1.13.0 | 差 |
|---|---:|---:|---:|
| noul（4,050） | 0.9322 | 0.9756 | −0.0434 |
| choice（1,050） | 0.8003 | 0.9122 | −0.1118 |
| score（2,400） | 0.8792 | 0.9138 | −0.0346 |
| **overall** | **0.8706** | **0.9339** | **−0.0633** |

JevBench 官方 `evaluate()` 只返回 coherence（本次 0.8579）；它不在该次运行中计算 gold accuracy/calibration，因此本表不把 JevBench 与其他集的 accuracy 直接横向比较。

## 4. 对比与解读

### 4.1 与本机实测直接对照的公开分数

- **When2Call**：本机 0.9083，略低于 Nemotron 官方 0.9148（−0.65 pp），高于 JEV 1.14 的 0.8165（+9.18 pp）。本地适配口径与官方 runner 不完全相同，但这个差距方向与公开榜单一致。
- **BANKING77**：本机 macro-F1 0.8923，低于 Nemotron 官方 0.9153（−2.30 pp），高于 JEV 1.14 的 0.7994（+9.29 pp）。本机 accuracy 0.8929，macro-F1 与 accuracy 接近。
- **EvalSafe O*NET**：本机 0.8706，比 JEV 1.13.0 的 0.9339 低 6.33 pp；noul/choice/score 三项都低于 JEV，choice 差距最大。这里 JEV 版本是 1.13.0，不是 Decision Index 的 1.14；且 JEV 分数是数据集的官方公开结果，本机是同一数据/指标下的本地渲染。
- **JevBench-mini**：本机 coherence 0.8579，高于公开榜中最高的非参考开源模型 Open-Jev-9B（0.8385），低于“输出恒定分布”的 Uniform 参考（0.8941）。这与 JevBench README 的提醒一致：一致性不是正确性，输入无关的常量模型可以拿到很高 coherence 而准确率很低。公开榜没有 TypeSafe Jev，无法做 JEV 对 JevBench 的直接对比。
- **CLINC150+OOS**：本机 macro-F1 0.9573，略低于 Nemotron 官方 0.9668（−0.95 pp），高于 JEV 1.14 的 0.9028（+5.45 pp）；accuracy 0.9509。OOS 样本占测试集的 1,000/5,500，模型把 907 条预测为 OOS，其余类别预测分布较均衡。

### 4.2 官方总体榜单的关系

- 在 Decision Index 0.4.1 上，**JEV 1.14 的 Full 更高**（60.24 vs 56.53），但 **Nemotron 的 Public index 更高**（70.61 vs 60.70）。0.4.1 的 Full 权重全部来自私有测试，公开 42 项在 Full 中权重为 0；因此不能把本报告这 5 个公开集的本地分数直接外推为 Full 排名。
- 在 Artificial Analysis Decision Index v2.1 上两者都是 66（官方公开值）；AA 的六个组件分数（如 AA-Paperclip 58、EvalSafe-O*NET-AA 83、When2Call 95 等）来自 NVIDIA 模型卡，本机没有复现这些私有/混合套件。
- 所以更准确的结论是：**公开决策任务上 Nemotron 3.5 Decision 与 JEV 互有胜负/局部接近，JEV 在完整私有 Full 口径仍领先；JevBench 的 metamorphic coherence 是另一条轴，不能替代任务正确率**。本机 FP8 16GB 部署不能作为官方 NVFP4 成绩的等价复现。

## 5. 官方榜单层面的对照（公开数据，非本机复现）

来自 [Jev Decision Index 0.4.1](https://huggingface.co/spaces/multimodalart/jev-decision-index) 的 `data/index.json`（生成时间 2026-12-12，Jev 1.14 lab run；Nemotron-3.5-Decision-8B 条目）：

| 指标 | Jev 1.14 | Nemotron 3.5 Decision 8B |
|---|---:|---:|
| Full score（`balanced_skill`） | 60.24 | 56.53 |
| Public index（`public_skill`） | 60.7 | 70.61 |
| Public breadth（`breadth_skill`） | 60.07 | 69.96 |
| Public raw balanced（`balanced_raw`） | 69.98 | 77.68 |

- Artificial Analysis Decision Index v2.1：Jev 1.14 = **66**，Nemotron 3.5 Decision = **66**（NVIDIA 官方模型卡与 AA 报道）。
- NVIDIA 模型卡给出的 0.4.1 结果（Full 56.53、Public 70.61）与上述榜数据一致；0.4.1 的 Full 由私有测试（60% same-skills + 40% new-domains）构成，公开 42 项分数在 Full 中权重为 0，因此“Public 领先、Full 落后”并不矛盾。
- 本机没有运行私有测试，也没有重跑完整 42 项公开套件；不能从这 5 个本地结果推出 Full 56.53/60.24。

## 6. 限制

- 16GB Ada 上放不下官方 BF16 或 NVFP4 原生配置；在线 FP8 为本地量化，不能代表官方 NVFP4 精确数值。
- 本机上下文只有 12K（原生 128K）；When2Call / BANKING77 / CLINC150 的输入估算远低于 12K，EvalSafe 最大约 8.5K token，均在 12K 内，未发生截断/拒绝。JevBench-mini 运行阶段的上下文为 8K，1,248 个请求全部完成。
- 2–4 的 prompt 是本地适配，不是官方套件逐字复现；因此与官方/ JEV 数字比较应先看口径，不应把差异全归因于模型能力。
- JEV 是闭源商业 API，本机没有运行 JEV；表中的 JEV 数字来自公开榜单/数据集。
- 未提交到任何公开榜单；JevBench-mini 的 TypeSafe Jev 对照在公开 `leaderboard.jsonl` 中不存在。
- 本次部署为单模型独占；其它模型（Qwen3.5-0.8B、Nemotron-3.5-Bolt-E2B、Qwen3.5-9B）在评测期间均未加载。

## 7. 复现

```bash
# WSL
cd /mnt/c/Users/admin/Documents/llm-study

# 1) 启动 Decision 模型（独占 16GB；约半分钟到 1 分钟 ready）
bash scripts/start-model.sh nemotron-3.5-decision-8b

# 2) JevBench-mini（官方 jevbench 0.1.0；约 9 分钟，顺序请求）
/opt/venv/bin/python bench/nemotron-decision/tools/run_jevbench.py

# 3) 其余四个测评集（约 45-60 分钟；脚本内先 EvalSafe，再 When2Call/BANKING77/CLINC150）
bash bench/nemotron-decision/eval/run_remaining.sh
```

- 结果 JSON / `summary.json` / 逐题预测在 [`bench/nemotron-decision/results/`](results/)；汇总对比文件为 [`results/comparison.json`](results/comparison.json)。
- 拟合/数据/对照来源保存于 [`bench/nemotron-decision/source/`](source/) 与 [`bench/nemotron-decision/data/`](data/)；模型卡与 vLLM 文档摘录也在 `source/`。
- JevBench 运行缓存与结果：[`results/jevbench-mini/`](results/jevbench-mini/)；EvalSafe：[`results/evalsafe/fp8-throughput-12k-grouped/`](results/evalsafe/fp8-throughput-12k-grouped/)。
- 网关验证：`curl -s http://127.0.0.1:8000/v1/models` 应包含 `nemotron-3.5-decision-8b`；`/v1/systemone` 经 `:8000` 按请求体中的 `"model"` 路由到 `:8004`。

## 8. 来源

- Model card：[NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)、[NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4)
- vLLM 文档：[Structured Decisions Models](https://docs.vllm.ai/en/latest/models/structured_decisions_models/)（`NemotronForDecision`、`/v1/systemone`、attention layout）
- Jev Decision Index：[HF Space](https://huggingface.co/spaces/multimodalart/jev-decision-index)（`data/index.json`、`data/methodology.json`）
- Artificial Analysis：[NVIDIA's Nemotron 3.5 Decision lands on the open weights Decision Index frontier](https://artificialanalysis.ai/articles/nvidia-nemotron-3-5-decision)
- JevBench：[JevBench/jevbench](https://huggingface.co/datasets/JevBench/jevbench)；`jevbench==0.1.0`
- EvalSafe O*NET：[typesafeAI/evalsafe-onet](https://huggingface.co/datasets/typesafeAI/evalsafe-onet)（`dataset.json` 明确 1−JSD 口径与 JEV 1.13 结果）
- When2Call：[nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call)（NAACL 2025）
- BANKING77：[PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77)
- CLINC150+OOS：[clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos)
