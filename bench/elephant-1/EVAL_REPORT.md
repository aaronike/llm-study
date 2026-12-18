# Elephant-1 9B（Tusk 0.3.2 · INT8）五集决策评测

- 日期：2026-12-18（Asia/Shanghai）
- 目标：调研截至 2026-12-18 公开、评分不输 Jev 且能在本机 16GB GPU 上部署的决策模型；选定后实际部署，并用与
  Nemotron-3.5-Decision-8B / Strata+Qwen / DeepSeek 完全相同的 5 个 decision 测试集评测。
- 评测页：<http://localhost:8000/study/eval#decision-compare>
- 页面数据：[`docs/data/decision-evals.json`](../../docs/data/decision-evals.json)
- 相关报告：[Nemotron-3.5-Decision-8B](../nemotron-decision/REPORT.md)、
  [Strata+Qwen](../qwen4-strata/EVAL_REPORT.md)、
  [DeepSeek thinking off](../opencode-go/EVAL_REPORT.md)、
  [DeepSeek thinking on](../opencode-go/THINKING_EVAL_REPORT.md)

## 1. 结论

- **目前能在 16GB 本机实际部署、且公开综合评分不输 Jev 1.14 的首选候选是 Elephant-1 9B**
  （Base Labs / Baseten；Qwen3.5-9B 的 9.4B 全量微调）。官方模型卡在 Jev Decision Index 0.4 上报
  **62.65 vs Jev 1.14 的 62.2**，并称五个公开领域均高于 Jev 1.14；15B 以下最佳、并列第 8/208。
  官方 BF16 单文件 17.95GB，放不进 16GB 卡；本轮用 Tusk 0.3.2 的 INT8 W8A8 部署成功，权重常驻
  6.46GiB、加载 6.7s，文本模式。
- **同五集实测不是“五项都超过 Jev”**：When2Call、BANKING77、CLINC150 三项高于本页既有 Jev 1.14
  公开参考，EvalSafe O*NET 低于 Jev 1.13.0 公开分 2.49 个百分点；JevBench-mini 连贯性 0.8275
  （无 Jev 公开行）低于现有本机全部四条基线，但其 base accuracy 91.59% 仍接近 Nemotron 的 91.80%。
  因此准确表述是：**官方 JDI 综合分不输 Jev 1.14；本地五集表现整体很强但互有胜负**。
- 直接数值（详见 §5）：When2Call **90.77%**（Jev 81.65%）、BANKING77 macro-F1 **93.19%**
  （Jev 79.94%）、CLINC150 macro-F1 **94.65%**（Jev 90.28%）、EvalSafe overall **0.9089**
  （Jev 0.9339）、JevBench-mini coherence **0.8275**（Jev 公开榜无该行）。
- 若把“不输 Jev”定义为**五个单集逐项都 ≥ Jev**，本轮候选没有在本机实测中达到这一更严格口径；
  Elephant-1 是中位/整体质量最高的本地候选，但 EvalSafe 与 JevBench 仍需保留上述差距。

## 2. 候选筛选

筛选日期 2026-12-18。这里把“不输 Jev”分成两条必须同时满足的条件：**公开证据至少持平 Jev 的决策评分**，以及
**在 16GB RTX 4070 Ti SUPER 上能实际加载**。Jev 的公开参考在不同榜、不同版本口径不同（本页五集用
Jev 1.14 / 1.13.0 的既有公开分；JevBench v1.5.4 快照的 Jev 是 1.13.0），下面分别标注。

| 候选 | 公开评分证据 | 16GB 本机部署性 | 处理 |
|---|---|---|---|
| **Elephant-1 9B**（Base Labs / Baseten，基于 Qwen3.5-9B 的 9.4B 全量微调） | 官方卡：Jev Decision Index 0.4 **62.65** vs **Jev 1.14 62.2**；公开 split 五个领域均高于 Jev 1.14；15B 以下最佳、并列第 8/208；AA 决策指数复刻 65.2（[HF](https://huggingface.co/baselabs/elephant-1)） | 官方 BF16 单文件 17.95GB，超 16GB；Tusk 0.3.2 INT8 常驻 6.46GiB，实测可跑 | **选中并完成五集** |
| Mammoth-1 27B | 同卡 Jev Decision Index 0.4 **71.24**，高于 Elephant 与 Jev 1.14 | 27B，Tusk INT8 权重约 25.95GiB / 需 48GB 级卡 | 不合 16GB |
| Perplexity Decider v1.2 | Jev Decision Index 0.4 **69.42** | 仅托管 API，无本地权重 | 不合“本机部署” |
| Cloudflare Clef-2 | 57B 级 MoE；官方短表在 When2Call / BANKING77 / CLINC150 等项高于 Jev 1.14（[changelog](https://developers.cloudflare.com/changelog/post/2026-12-11-clef-2-workers-ai/)） | 约 114GB BF16，权重远超 16GB；仅托管/超大卡 | 不合 16GB |
| AutoTrust-JEV-27B-v1.1 | 27B 开放决策模型，`library_name: vllm` | 27B，官方 BF16/FP8 路线超 16GB；未见 16GB 级官方量化配方 | 未选 |
| Winnow-12B Q8 | BenchLM 的 JevBench v1.5.4 快照 #2：**73.23**（95% CI 72.02–73.99）vs **Jev 1.13.0 72.13**；Q8 公开子集与 Jev 1.13 同为 85.71%（[BenchLM](https://benchlm.ai/decision-models)、[HF](https://huggingface.co/EldanRing/Winnow-12B)） | Q8 GGUF 12.08GB；官方文档在 RTX 5070 Ti 16GB 上测得 64K 配置可用；但 `/v1/systemone` 最多 **64 个 options/题**，本页 BANKING77（77 选 1）与 CLINC150（151 选 1）无法原生提交 | 可选后备；未选 |
| Cygnet（blockbrain） | BenchLM 同一 JevBench v1.5.4 快照 #1：73.70 | 冻结 Gemma 4 12B IT + 单 token 字母读出/shim 配方，不是新训练的决策模型；有 Q8 量化路径（12B + shim） | 未选（配方型） |
| JevK5 v0.3 4B | BenchLM 同一快照 #4：**71.90**，略低于 Jev 1.13.0（72.13）；JevBench 231 公开题准确率 89.2%（第三方 Trutina 报告）；Apache-2.0 | 4B，BF16 约 8.4GB + `jevk5` 运行时；支持最多 255 选项 | 接近但综合分未过 Jev；未选 |
| Plumb-4B | JevK5 的 4B 微调；JevBench 231 公开题准确率 90.0%；硬题 80.2%（[HF](https://huggingface.co/crh225/plumb-4b)） | 4B，约 10GB（BF16）；复用 `jevk5` 运行时 | 值得后续对照；本次未选 |
| vev-4b-v2 | Jev Decision Index vision 公开 72.90 / Full 64.80（≤5B 第一）；文本公开 60.32；JevBench 公开 83.55%（[HF](https://huggingface.co/CountingSheep/vev-4b-v2)） | 4B，权重约 9.1GB，可跑 | 文本主项低于 Jev；CC-BY-NC-4.0；未选 |
| Nemotron-3.5-Decision-8B | 本机已有；本页五集基线；官方 AA 决策指数 66，与 Jev 1.14 持平 | vLLM 在线 FP8，已占 12K 上下文 | 既有基线 |
| Jev 1.14 / 1.16、Gemini Decision、Liquid d1-ultra 等 | 托管或闭源 API；不提供可自托管权重 | — | 不合“本机部署” |

**选择 Elephant-1 9B 的原因**：它是上表中唯一同时满足“官方公开对比直接不输 Jev 1.14”与“开源权重、可在本机 16GB
以量化方式实际加载”的已训练决策模型；官方权重 9.4B 的 17.95GB BF16 单文件放不进 16GB，而 Tusk 0.3.2 的
INT8 W8A8 只占 6.46GiB 常驻显存，并原生支持 255 个选项（覆盖 77/151 类分类任务）。Winnow/Cygnet 在 JevBench
v1.5.4 上靠前，但 Winnow 的原生 API 有 64 选项上限、Cygnet 是配方而不是新的决策模型权重；JevK5 综合分略低于
Jev 1.13；Plumb 是更有希望的 4B 后续候补。

注：Elephant-1 的 JDI 0.4 对比和 JevBench v1.5.4 是不同榜单/版本；本页的五集是项目既有的本地题面适配，不是任何
官方榜的提交，不能把三者数值直接换算。

## 3. 部署

### 3.1 权重

- 仓库：`baselabs/elephant-1`（[Hugging Face](https://huggingface.co/baselabs/elephant-1)），17 个文件，本地快照 18GB；
  `model.safetensors` 为 17.95GB BF16。9.4B 参数、16K 上下文；Qwen3.5-9B 全量微调，视觉编码器冻结但本轮
  `--no-vision` 不使用；许可为 MIT（Baseten 修改）+ Apache-2.0（Qwen 基座）。
- 下载：`hf download baselabs/elephant-1 --local-dir /models/elephant-1`（从 HF 官方 Hub，走本地代理；模型不放进仓库）。

### 3.2 推理引擎与依赖

- 官方 Base Labs 路径是 `qev`/OneJev BF16 + `serve.patch`，需要同时加载 17.95GB BF16 权重，16GB 卡不可行。
- 本轮使用独立开源引擎 **Tusk v0.3.2**（[GitHub](https://github.com/ljt019/tusk)，MIT）：
  - 发布包 `tusk-0.3.2-x86_64-linux-cuda12.9.tar.gz`，SHA-256
    `5717338a881628f6d881d8c52d4a18f8026d8ea88528e8739d756656d389895a`，已校验。
  - 适配 Ada `sm_89`；INT8 权重（W8A8，Hadamard 旋转），`--cpu-embed`、`--no-vision`，文本任务。
  - Tusk 的 release 依赖 CUDA 12.9 用户态库，但会 dlopen 无版本号库名；本机用 pip CUDA 12.9 wheels
    （`nvidia-cuda-runtime-cu12 12.9.79`、`nvidia-cublas-cu12 12.9.3.13`、`nvidia-cuda-nvrtc-cu12 12.9.86`）并在
    `/opt/tusk/cuda129/lib` 建 `libcublas*.so → .so.12` 等符号链接，`LD_LIBRARY_PATH` 再附加 `/usr/lib/wsl/lib`。
    否则会错误加载系统 CUDA 12.0 的 `libcublasLt.so` 并报 `CUBLASLT_MATMUL_DESC_A_SCALE_MODE` 无效。
  - `tusk tune-gemm` 已在本机完成并缓存；启动时实际加载权重 6.70s。
- 启动脚本：[`scripts/start_tusk_elephant.sh`](scripts/start_tusk_elephant.sh)。实际使用：

  ```bash
  /opt/tusk/tusk-0.3.2-x86_64-linux-cuda12.9/tusk serve \
    --model /models/elephant-1 --model-name elephant-1 \
    --quant int8 --cpu-embed --no-vision \
    --gpu-memory-utilization 0.90 --max-branch-tokens 16384 --max-request-tokens 65536 \
    --max-batch-requests 32 --host 0.0.0.0 --port 8006
  ```

- 启动后 `/health`：`quant_mode=int8_w8a8`、`cpu_embed=true`、`multimodal=false`、
  `resident_vram_gib=6.46`、`vram_budget_gib=14.393`、前缀池 5.64GiB、`fork_mode=batched`、
  `fork_max_abs_diff=0.0`、`calibration=none`、`prompt_version=qev-labels-v2`。负载时整卡约 15.2/16.0GiB 已用。
- 16GB 单卡不能同时放默认 Decision vLLM（约 12GB）；评测期间已停止 default Decision，结束后已恢复，详见第 7 节。

## 4. 评测协议

- 与既有四条本机基线使用**同一批 5 个测试集与同一批题面**：
  When2Call（3,652 题，4 选 1）、BANKING77（3,080 题，77 选 1，macro-F1）、CLINC150+OOS
  （5,500 题，151 选 1，macro-F1）、EvalSafe O*NET（150 文档 / 7,500 题，官方 JSD 目标）与
  JevBench-mini（240 cases / 1,248 requests / 12,072 questions，metamorphic coherence）。
- 调用复用 `bench/nemotron-decision/eval`：`DECISION_ENDPOINT=http://127.0.0.1:8006/v1/systemone`、
  `DECISION_MODEL=elephant-1`、并发 16；When2Call / BANKING77 / CLINC150 / EvalSafe 用 throughput tag，
  BANKING77/CLINC150 用 minimal 选项描述；EvalSafe 按文档分组一次请求 50 题；JevBench 用默认精度标签。
- Tusk 自己的请求结构只接受 `model` / `state` / `questions`（以及可选 `media`），额外顶层
  `read_kwargs` 会被忽略，因此本机数字使用的是 **Tusk 自身的提示排版**，不是 Nemotron 的
  `state_sees_no_questions` 布局。Tusk 的 `fork_mode=batched` 与逐题顺序模式数值一致（最大差 0）。
- 辅助口径与既有页面相同：Elephant 没有生成 token，返回的是选项概率；EvalSafe 的 argmax 准确率、
  JevBench base accuracy 用于跨系统可算的硬标签辅助比较。`JEV` 列仍是既有公开参考，未在本机运行。
- 评测运行脚本：[`scripts/run_elephant_decision_evals.sh`](scripts/run_elephant_decision_evals.sh)；
  日志在 `bench/elephant-1/results/eval-logs/`。

## 5. 全量结果

### 5.1 五集对照

全部为本机完整测试集，`errors=0`、无回退、无缺失；原始终端与 summary 见 `results/eval-logs/` 及
`bench/nemotron-decision/results/`。

| 测评集 · 指标 | **Elephant-1 9B 本机**（Tusk INT8） | Jev 公开参考 | Nemotron-3.5-Decision-8B | Strata+Qwen | DeepSeek thinking off | DeepSeek thinking on |
|---|---:|---:|---:|---:|---:|---:|
| When2Call · accuracy | **90.77%**（3315/3652） | 81.65%（Jev 1.14） | 90.83% | 60.35% | 67.50% | 78.40% |
| BANKING77 · macro-F1 | **93.19%**（accuracy 93.21%） | 79.94%（Jev 1.14） | 89.23%（89.29%） | 72.45%（73.28%） | 76.77%（77.79%） | 80.27%（80.94%） |
| CLINC150+OOS · macro-F1 | **94.65%**（accuracy 92.15%） | 90.28%（Jev 1.14） | 95.73%（95.09%） | 79.34%（79.11%） | 88.19%（87.51%） | 91.93%（91.33%） |
| EvalSafe O*NET · overall_performance | **0.9089**（argmax 80.89%） | 0.9339（Jev 1.13.0） | 0.8706（75.61%） | 0.8058（74.60%，one-hot） | 0.8411（80.07%，one-hot） | 0.8628（85.55%，one-hot） |
| JevBench-mini · coherence | **0.8275**（base acc 91.59%） | —（公开榜无 TypeSafe Jev 行） | 0.8579（91.80%） | 0.8480（86.74%，one-hot） | 0.8800（90.87%，one-hot） | 0.8911（92.05%，one-hot） |

补充分项：

- **When2Call**：BFCL v2 Live Multiple 2,696/2,901 = 92.93%；BFCL v2 Live Simple 619/751 = 82.42%。
- **EvalSafe**：by_kind score 0.9065、noul 0.9596、choice 0.8607；argmax 准确率 80.89%
  （6,067/7,500；score 69.54%、noul 90.02%、choice 71.62%）。overall 高于现有全部本机基线，
  但低于 Jev 1.13.0；argmax 低于 DeepSeek thinking on 的 85.55%。
- **JevBench-mini**：240 cases、1,248 requests、50/50 checks 达到 ≥0.95 coverage，1,468 outcomes，
  0 skipped，`errors=[]`，`truncated_by_budget=false`；五维 REP 0.8861、BAT 1.0000、
  MEA 0.5539、LOG 0.9333、CHO 0.7639。base accuracy 1,775/1,938（302 个 unknown gold 不计）。

关键差值：

| 对照 | When2Call | BANKING77 macro-F1 | CLINC150 macro-F1 | EvalSafe overall | JevBench coherence |
|---|---:|---:|---:|---:|---:|
| Elephant − Jev 公开 | **+9.12 pp** | **+13.25 pp** | **+4.37 pp** | −2.49 pp | — |
| Elephant − Nemotron 本机 | −0.06 pp | **+3.96 pp** | −1.08 pp | **+0.0383** | −0.0304 |

### 5.2 运行与资源

| 测试集 | 规模 | 并发 | elapsed（s） | 说明 |
|---|---|---:|---:|---|
| When2Call | 3,652 题 | 16 | 609.3 | 0 errors；median latency 2,431 ms（含排队） |
| BANKING77 | 3,080 题 | 16 | 326.3 | 0 errors；median 1,693 ms |
| CLINC150+OOS | 5,500 题 | 16 | 949.6 | 0 errors；median 2,759 ms |
| EvalSafe O*NET | 150 docs / 7,500 题 | 16 | 244.5 | 0 errors；case median 25.0 s |
| JevBench-mini | 240 cases / 1,248 requests / 12,072 questions | 16 | 134.8 | 0 skipped；无截断 |

- 五集连续墙钟约 **37 分 44 秒**（含脚本切换开销约 37 分 51 秒）。
- 无 API 调用、无 token 费用、无生成 token；Tusk 返回的是选项概率。该运行不计入（也不消耗）
  既有 3 亿远程 token 预算。
- 运行期间整卡约 15.2/16.0GiB 已用；Tusk 常驻权重 6.46GiB，预算 14.39GiB。运行前已停默认
  Decision vLLM；相同的默认 Decision 服务在评测后恢复。

## 6. 限制与结论

- **量化与引擎**：本轮是 Tusk 0.3.2 的 INT8 W8A8（含 Hadamard 旋转）+ `--cpu-embed --no-vision`，
  不是 Base Labs 官方 OneJev/qev BF16 路径；模型卡上的 62.65 / 五个领域等是官方 BF16 结果，
  本机是独立第三方引擎的量化复测，差异不能全归因于模型。Tusk 健康信息中 `calibration=none`，
  未另做温度/校准拟合。
- **排版与适配**：五集沿用项目既有题面适配，不是官方 Decision Index runner；Tusk 使用自己的标签
  提示并忽略 `read_kwargs`，所以本机数值也不等价于在官方纳排的 throughput/precision 布局下重跑。
  `JevBench-mini` 是本项目使用的 `JevBench/jevbench` metamorphic coherence 套件，**不是**
  Benchmark Heaven 的 JevBench 综合榜；二者同名但任务、指标不同，数值不可互比。
- **版本**：JEV 参考仍是此前的 Jev 1.14（When2Call/BANKING77/CLINC150）和 Jev 1.13.0（EvalSafe）
  公开值，未在本机运行 Jev；官方 Elephant 模型卡引用 Jev 1.14。Jev 新版本的公开分未在本报告重算。
- **能力边界**：只测文本，未测视觉/图像；9.4B 模型在 16GB 卡上只能以 INT8 单卡运行，不能同时保留
  默认 Decision 服务；16K 上下文；未验证长上下文 >16K、chat 或工具调用输出质量。
- **统计**：非 JevBench 集为单次全量运行，没有重复种子或显著性检验；公共训练数据是否与这些
  测试集有交集未做独立污染审计；JevBench 的 bootstrap CI 和 50 项检查已在上文记录。
- **结论**：截至 2026-12-18，在“公开综合评分不输 Jev 1.14 + 16GB 可部署”的筛选中，
  Elephant-1 9B 是最强且有直接公开比较的本地模型；其官方 JDI 0.4 高于 Jev 1.14，并在
  When2Call/BANKING77/CLINC150 三项本机对照中超过既有 JEV 公开参考。它并没有在五集逐项
  都击败 Jev：EvalSafe 低 2.49 pp，JevBench coherence 也低于现有本机基线；JevBench base accuracy
  则基本与 Nemotron 持平。后续如果目标是 EvalSafe 的极值或 JevBench 一致性，应优先在
  EvalSafe 上校准/选型，并单独比较 JevBench 榜单的候选（如公开榜领先的 Winnow-12B Q8、Cygnet，
  JevK5 v0.3、Plumb-4B），而不是把这五集当作同一榜单。

## 7. 复现与服务状态

- 环境：WSL2 Ubuntu 24.04；RTX 4070 Ti SUPER 16GB（Ada `sm_89`）；WSL 报告 driver 621.47 /
  CUDA driver API 13050；主机内存 31GiB。WSL 默认无法直连 Hugging Face，下载和代理访问通过
  本地代理完成。 
- 复现步骤（完整细节见 §3 / §4）：

  ```bash
  # 1) 停默认 Decision，为 Tusk 腾出整卡
  bash scripts/stop-model.sh nemotron-3.5-decision-8b

  # 2) 下载模型，准备 Tusk 0.3.2 + CUDA 12.9 用户库
  hf download baselabs/elephant-1 --local-dir /models/elephant-1
  #    启动 Tusk（脚本内为机器路径，可按实际 TUSK/CUDA_LIBS/MODEL 覆盖）
  bash bench/elephant-1/scripts/start_tusk_elephant.sh

  # 3) 用同一 harness 跑完 5 集，然后重新生成页面快照与审计
  ELEPHANT_CONCURRENCY=16 bash bench/elephant-1/scripts/run_elephant_decision_evals.sh all
  python3 bench/qwen4-strata/scripts/build_decision_eval_json.py

  # 4) 停止 Tusk 并恢复默认 Decision
  kill $(cat /opt/tusk-server.pid)
  bash scripts/start-model.sh nemotron-3.5-decision-8b
  ```

  注意：`start_tusk_elephant.sh` 的默认路径是本次机器路径；新环境需先按 §3.2 安装 Tusk 发布包、
  CUDA 12.9 wheel 和 unversioned 符号链接。Tusk 与默认 Decision 在 16GB 卡上不能同时加载。
- 运行中曾尝试为 Tusk 源码构建安装系统 CUDA 12.0 toolkit/ninja；这导致默认 vLLM 的 FlashInfer
  sampling 试图用 CUDA 12.0 nvcc 编译 `--compress-mode=size` 失败。最终未使用源码构建，已卸载
  `nvidia-cuda-toolkit` / `nvidia-cuda-dev` / `ninja-build` 并恢复默认 vLLM（30s ready）。若在此
  机器上重新安装系统 nvcc/ninja，需要同时使用 CUDA 13 nvcc，或设置
  `VLLM_USE_FLASHINFER_SAMPLER=0`。
- 验收结果（2026-12-18，最终数据与页面变更后）：
  - `python3 scripts/tools/check_static_site.py`：**31 passed / 6 warnings / 0 failures**
  - `python3 scripts/tools/cdp_static_publish.py`：**20/20 通过**
  - `python3 bench/qwen4-strata/scripts/smoke_decision_ui.py`：**18/18 通过**（mock 数据，五卡片 / 八列）
  - `python3 bench/qwen4-strata/scripts/check_live_decision_ui.py`：**21/21 通过**（live 网关：5 张系统卡、
    5 行、11 条脚注、6 个 one-hot 标签、无 console error）
- 服务状态：评测完成后已停止 Tusk（:8006 down、无 Tusk 进程），恢复默认
  **Nemotron-3.5-Decision-8B**（:8004 up；网关 `/v1/models` 能列出，网关 `/v1/systemone` 小请求
  HTTP 200 正常返回）。Elephant-1 权重、Tusk 二进制和启动脚本保留在 `/models/elephant-1`、
  `/opt/tusk` 与仓库中；默认在线服务没有切换，如需试用 Elephant-1 需按上面步骤切换。 
- 运行日志与证据：
  - 评测日志：`bench/elephant-1/results/eval-logs/{when2call,banking77,clinc150,evalsafe,jevbench}.log`
  - 评测结果：`bench/nemotron-decision/results/when2call/elephant-1-9b/`、
    `banking77/elephant-1-9b-min/`、`clinc150/elephant-1-9b-min/`、
    `evalsafe/elephant-1-9b-grouped/`、`jevbench-mini-elephant/`（均相对 `bench/nemotron-decision/results/`）；
    汇总索引为 `docs/data/decision-evals.json` 与
    `bench/qwen4-strata/results/decision-evaluation-audit.json`
  - Tusk 证据：`bench/elephant-1/results/deploy/tusk-health.json`、`tusk-server.log`、
    `nvidia-smi-at-eval-end.txt`、`tusk-version.txt`
  - 本轮没有新增 API key、没有使用远程付费 API；Elephant 本地推理不消耗远程 token 预算。
