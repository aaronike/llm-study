# 页面结构 & 知识点审查（2026-12-18）

> 范围：`docs/*.html` 共 13 个文件（11 个知识页 + 1 个部署管理 + `index.html` 副本），以及 `docs/data/*.json` 快照、`docs/assets/runtime.js`、`docs/data` 生成流程。
> 方法：结构解析脚本（标题/章节/导航/锚点/外链/体积）+ 现场 API 探测（`:8000` `:8010`）+ 逐页抽读；三条子审（模型/评测方向那条因工具错误中断，该范围由主线补审）。
> 现场基线：审查开始时本地 `main` = `820d514`，另有他人未提交 WIP（`README.md`、`docs/eval.html`、`docs/data/decision-evals.json`、`bench/**`）；审查期间对方已把它提交为 `297e09f`，本审查不把这些 WIP 算作缺陷。
> 服务状态：`:8000/:8010/:8080` 在线；`:8004`（Nemotron-3.5-Decision-8B，vLLM 0.36 nightly）健康；`:8001-8003` 未运行。

## 0. 结论

- **结构**：✅ 两级信息架构清楚（一级 6 项，二级按「模型 / 调优 / 评测」三组），静态/实时双模式机制完整，静态自检 `31 passed / 6 warnings / 0 failures`，部署管理页从发布产物中剔除。⚠ 主要问题是**"本机 / 当前"口径分裂且过期**：多个知识页的基线停在 2026-12-09 的 SmolLM2-135M 时代，与现网 4 模型（仅 Decision-8B 在跑）不一致。
- **知识点**：覆盖广（推理两阶段、指标、KV、批处理、显存账本、量化、投机解码、上下文、算子级架构、模型谱系、P/D 分离、评测、决策模型、Strata 实测）。缺口集中在三块：**采样/解码策略**、**注意力核心数学与 FlashAttention**、**评测方法论**（页面上有结果、缺方法）。
- 待修事项分三档：**P0 12 条**（明确错误或误导，多为过时数字/状态/公式）→ **P1 15 条**（口径、缺口、静态快照）→ **P2 10 条**（元数据、样式复用、结构整理）。

## 1. 页面清单与结构

| 页面 | 行数 | 大小 | 一级组 | 二级组 | 主题 | 数据/渲染 | 备注 |
|---|---:|---:|---|---|---|---|---|
| `index.html` | 758 | 35KB | — | — | 站点入口 = `study.html` 的**逐字节副本** | 静态 | 一致（已验证 identical） |
| `study.html` | 758 | 35KB | 概览 | — | LLM 推理基础 9 节 | 全静态 | 有 TOC/锚点；数字带出处 |
| `model.html` | 1548 | 82KB | 模型 | 多模型 | 当前部署模型结构图 / tokenizer / 参数 | `/study/api/models` + `/tokenize` + `/v1/completions`（live） | 无 TOC；JS 64KB |
| `models.html` | 988 | 47KB | 模型 | 谱系 | 14 家族对比 / roofline / 显存阶梯 | `/study/api/model` + `/study/api/metrics` | 无 TOC；135M 基线 |
| `systemone.html` | 585 | 29KB | 模型 | SystemOne 原理 | 决策接口 / typed questions / 本地对照 | 纯静态 | 内容新、清晰 |
| `arch.html` | 1309 | 67KB | 架构 | — | 拓扑 / 算子→kernel→SASS / roofline / 动态分析 | `/study/api/metrics`、`/study/api/model`、`data/arch.json` | 无 TOC；135M 回退常量 |
| `tuning.html` | 2140 | 136KB | 调优 | 调优手册 | 20 项优化矩阵 + 基线 + 附录 A/B/C | 纯静态（内联 JS 仅 0.9KB） | 有 TOC；**基线为 135M** |
| `kvcache.html` | 863 | 43KB | 调优 | KV Cache | 诊断：两个 0 / 公式 / 实测 / 前缀缓存 | `data/kvcache.json` | 135M 实验（2026-12-10） |
| `quant.html` | 1223 | 65KB | 调优 | 量化 | FP8 覆盖 / 混合精度 / 逐层漂移 | `data/quant.json` | 135M 为主；有 9B 段落 |
| `pd.html` | 565 | 37KB | 调优 | KV 分离 / P-D | 系统图 / 时序 / KV 交接 / 故障 / 本机结论 | 纯静态 | 有 TOC；结论仍写"面向小模型调优" |
| `eval.html` | 2297 | 117KB | 评测 | 评测控制台 | 决策模型对照 + lm-eval 矩阵 + 发起/历史/明细 | `data/decision-evals.json` + `/api/*` | 无 TOC（应用型）；有 WIP |
| `strata.html` | 1170 | 52KB | 评测 | Strata 实测 | Qwen4-35B-A3B 同机引擎对照 | `data/strata.json` | 有 TOC；边界写得很清楚 |
| `deploy.html` | 931 | 38KB | 部署管理 | — | 模型卡片 / 启停 / 指标 / 压测 | `/study/api/deploy` 等（**仅 live**） | 静态站剔除；拓扑文案缺 :8004 |

导航：一级 6 项（概览 / 模型 / 架构 / 调优 / 评测 / 部署管理）+ 二级 `.subtabs`（模型：多模型/谱系/SystemOne；调优：调优手册/KV Cache/量化/KV 分离；评测：控制台/Strata）。所有页面 `active` 高亮正确，没有孤立页面。

### 发布链路（正常）

- `pages.yml`：`check` job 跑 `scripts/tools/check_static_site.py`；`deploy` 把 `docs` 拷到 `_site` 后删掉 `deploy.html` / `data/deploy.json`，再以 `--published` 复检。
- `runtime.js`：`/study/...`→扁平 html、API→`data/*.json`、`data-live-only` 元素在静态模式隐藏。`PAGE_MAP` 已含 `/study/deploy` 之外的 12 个页面。
- 现场 `check_static_site.py`：31 passed / 6 warnings / 0 failures（警告均为设计内的静态降级：bench/embed/tokenize 等）。

## 2. 知识点覆盖矩阵

| 主题 | 覆盖位置 | 评价 / 缺口 |
|---|---|---|
| prefill / decode、算力 vs 带宽 | study §1、arch、models、tuning | ✅ 完整，含 9B 实测 |
| TTFT / ITL / TPOT / 吞吐 | study §2、tuning、arch | ✅ 指标定义与制约关系清楚 |
| KV Cache 公式 / 块 / 前缀缓存 | study §3、kvcache | ⚠ 公式与 block_size=64 只对 SmolLM2 成立；当前 Qwen3.5 `block_size=576`，混合架构还含 GDN state |
| 连续批处理 / 分页 / 抢占 / chunked prefill | study §4、tuning | ✅ |
| 显存账本（权重+KV+图+激活） | study §5、arch、tuning | ✅ 有实测增量表与反推 |
| 量化（FP8 W8A8、INT4、NVFP4） | study §6、quant、tuning | ⚠ quant 页主体是 135M 旁实验，"当前 :8002 是 FP8" 与现网相反 |
| 投机解码 / MTP | study §7、tuning | ✅ 含 OOM 记录；§7 收益表述可更严谨（见 P2） |
| 长上下文 | study §8、strata（1M） | ✅ |
| 算子 → kernel → SASS / roofline | arch、models | ⚠ 常量与当前模型脱节（85 vs 176.5 TFLOPS；135M 回退） |
| 模型结构 / 谱系 | model、models | ⚠ 缺 Decision-8B（ministral3 双向注意力）专门章节；models 页缺 Qwen3.5 混合/MLA/MQA 对比 |
| MoE / 专家 offload | models、strata | ✅ Strata 页讲得很细；models 只有名称 |
| 注意力变体（GQA/MQA/MLA/混合） | models、model、study 零散 | ⚠ 无专门的"注意力家族"小节；`MQA` 被误标为 `GQA` |
| P/D 分离 | pd、tuning | ✅ 概念完整；本机结论前提过期 |
| 评测方法（loglikelihood / pass@k / 样本量 / thinking 口径） | eval 有口径片段；`notes/EVAL_RESULTS.md` 有方法论 | ⚠ 页面上缺"评测方法"章节；决策对照"5 题面"与 lm-eval"3×13"两套体系并列，需要读者自己拼 |
| 决策模型 / SystemOne | systemone、eval | ✅ 新且完整 |
| Strata 引擎实测 | strata | ✅ 有明确边界与未复现项 |
| 部署管理 | deploy | ✅（仅本机） |
| **采样与解码策略**（temperature / top-p / top-k / penalty / seed / stop） | 几乎没有（tuning 15 处零星，全是参数说明） | ❌ 缺一个基础章节/页 |
| **注意力核心数学**（QKᵀ、scale、causal mask、softmax、PV、FlashAttention、online softmax） | 几乎只有名词 | ❌ 缺 |
| Tokenizer / chat template / thinking 机制 | model 页有 tokenizer 实演；eval 提 thinking 口径 | 部分覆盖 |

## 3. 问题清单

### P0（明确错误 / 过期状态 / 误导，建议优先修）

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| P0-1 | `tuning.html:283-287, 382-404` | 页面 chips / KPI / "实际启动命令"全是 2026-12-09 的 **SmolLM2-135M**（0.25 GiB 权重、3.87 GiB KV、180,224 tokens）；"本部署状态"列、建议 `gpu-memory-utilization 0.30 → 0.50~0.60`（`:1567,1603`）按 135M 场景给出，与 9B 实配 0.90 + fp8 冲突 | 把 135M 数据移入"历史基线"附录；基线表改成 4 模型（registry）；参数建议按模型分栏 |
| P0-2 | `kvcache.html:201-218, 341-402, 478, 500-519` | "现网 :8001"仍是 135M（0.30、180,224 tokens、76.8% 命中）；`docs/data/kvcache.json` meta 证实是 SmolLM2 实验；现网快照 `metrics.json` 已是 qwen3.5-0.8b（命中 0.0685%，block 576） | 全页改为"2026-12-10 历史实验（SmolLM2-135M）"，标题/副标题加日期；"现网"表述删掉或换成当前模型 |
| P0-3 | `quant.html:216-256, 391, 818, 870` | 页面对象是 135M（120/122 linear、163 MB）；`:8002 是 FP8 形态`、`:8001 bf16 参照（smollm2-135m）` 与 registry 相反（8002=0.8B **bf16**、8001=9B FP8 且离线） | 区分"方法学实验（135M）"与"9B 生产配置"；端口/模型名从 registry 取 |
| P0-4 | `tuning.html:352, 457, 536, 555, 2069`、`study.html:388` | "本机部署 block_size=64" 与当前 Qwen3.5 实际（`metrics.json`：block_size=576、mamba_block_size=576）不符；KV 公式未覆盖混合架构 GDN state | 按模型列 block size；加"混合架构 KV"说明；"本机"改为具体模型名 |
| P0-5 | `models.html:625, 693, 743` vs `arch.html:456, 462` | `GPU_TFLOPS = 85` 与 arch 页 `176.5 TFLOPS` 不一致 → prefill 算力下限差 ~2× | 统一为 176.5（dense）；或统一标"规格值/实测值" |
| P0-6 | `models.html:893` | 显存阶梯写 `SmolLM2-135M · 当前部署` — 当前部署是 4 模型，当前离线 | 改为"历史基准"或换当前模型 |
| P0-7 | `study.html:371-373`（状态标签）、`:377` | 0.8B / Nemotron 标"运行"、9B"离线"是 12-10 快照；现只有 :8004 Decision-8B 健康；表中缺第 4 个注册模型 | 静态页标注快照日期，或改为读 `/study/api/models` 的实时状态；补 Decision 行（ctx 12288, FP8） |
| P0-8 | `deploy.html:362, 365, 380`（另有 `:364` "vLLM 0.35.0"） | 拓扑/页脚写 `127.0.0.1:8001/:8002/:8003`、模型枚举 3 个；缺 `:8004` 与 vLLM 0.36 nightly | 拓扑文案改为指向 registry，或列出 4 个端口/两个 vLLM 环境 |
| P0-9 | `arch.html:628-643, 732-786, 1031-1069` | `DEF` 回退到 SmolLM2-135M（`wBytes = N*2`、`kwBlocksDefault`）；缺 breakdown 时静默使用 135M 常量 + 当前模型 metrics 混算；当前 Decision-8B 下会得"实测 > 理论"、ITL 预算为负 | 回退时显示"无数据"；按模型绑定 weights/metrics；`wBytes` 读 registry 的 quantization（FP8 ≈ 1B/参数） |
| P0-10 | `arch.html:775-777` | KV 缺省回退 `2816×64=180,224 tokens`（135M），当前模型 `kv_cache_size_tokens` 缺失时仍注入旧池 | 缺失显示"—"；Decision-8B 这类模型走单独分支 |
| P0-11 | `models.html:475` | "每 token 读 2·N 字节权重，**只做 2·N 次 MAC**" → 应为 N 次 MAC = 2N FLOPs（否则 AI 与公式自相矛盾） | 改 "N 次 MAC（2N FLOPs）" |
| P0-12 | `quant.html:433-439` | `W4A16（INT4 RTN 估算）` 行混入 `--quantization nvfp4_weight_only`（NVFP4 是 4-bit FP，不是被测 INT4/RTN） | 拆行；未测写"未测" |

### P1（口径不一致 / 重要缺口）

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| P1-1 | `docs/data/models.json`、`model.json`、`v1-models.json`、`model-presets.json` | 静态快照停在 12-10：只有 3 模型、`healthy` 标 0.8B/bolt 为 true、`model.json` 是 0.8B 且 `breakdown=null`；与 live（4 模型、仅 Decision 健康）不一致；页面"多模型结构"默认即回退 135M | 刷新快照（`deploy/export_static.py`），或在页面显式标"快照时间"；导出脚本补 `/study/api/deploy` 与 4 模型 |
| P1-2 | `model.html` | 无 `ministral3` / `NemotronForDecision` 专属渲染；live 默认模型已变成 Decision-8B，`drawMicro` 走 `standard` 模式，没有双向注意力/readout 语义；hyperparams 可能缺项 | 增加 Decision 分支（双向注意力、readout、无 decode 循环）或引导到 `systemone.html` |
| P1-3 | `arch.html:537-595`、`models.html` 动态分析 | 对任意 `/study/api/model` 都按自回归 LM 算 prefill/decode/ITL/roofline；Decision-8B 不该有 ITL/KV | 加模型类别判断；Decision 时隐藏 ITL/prefill 并跳 `/study/systemone` |
| P1-4 | `tuning.html:602` | 称 `prefix_cache_hit_rate` 在 `/metrics` 可见；vLLM 只暴露 `vllm:prefix_cache_queries_total` / `prefix_cache_hits_total`（gateway 自己算比率） | 改写成"两个 counter 的增量比" |
| P1-5 | `tuning.html:392, 607` / `kvcache.json` / `metrics.json` | 命中率三组互斥数字：79–85%、76.8%、0.0685%，无时间/模型/口径标注 | 统一按 counter 重算并注日期+模型 |
| P1-6 | `kvcache.html:587-588, 604`；`quant.html:828, 961`；`eval.html:565` | 命令/路径指向已不存在的 `wsl-setup/` 旧 workspace；现脚本在 `scripts/tools/kvcache_probe.py`、`quant_drift.py` | 全站替换为当前仓库相对路径 |
| P1-7 | `quant.html:827-829, 960-962`、`kvcache.html:582` 等 | runbook 命令仍是旧实验参数（SmolLM2 / 135M），照抄会在当前 9B 上 OOM（如 `--gpu-memory-utilization 0.50~0.60` + 9B 10.71 GiB） | 命令从 `start-model.sh` / registry 复制；加"不适用于 9B"的显式提示 |
| P1-8 | `pd.html:539` | 本布置结论写 "面向的是小模型调优" — 现在不是小模型（9B FP8 10.71 GiB / Decision-8B） | 改写为"单卡显存已被权重占满，无第二池/高速互联" |
| P1-9 | `study.html` §3-§8 与 `kvcache/quant/tuning` | 同一组概念多处重复且数字各自演变（9B 18GB/10.71GiB、135M、0.8B 混用；单位 GB/GiB 混用） | 明确分工：概览=概念+当前快照；专题页=深挖；概览内链而非重复 |
| P1-10 | `study.html`、`arch.html`、`models.html` | **缺采样策略**（temperature/top-p/top-k/penalty/seed/stop）、**缺注意力核心数学**（QKᵀ/scale/mask/softmax/PV、FlashAttention）、**缺评测方法论**（loglikelihood vs 生成、pass@k、样本量/置信） | 各增一节或新页：`/study/sampling`、注意力并入 model/arch、评测方法并入 eval |
| P1-11 | `models.html:684` | `heads === kvh ? 'MHA' : 'GQA'` → MQA（如 Nemotron-Bolt 8/1）被标成 GQA | 三分支（MHA/GQA/MQA）+ MLA |
| P1-12 | `models.html:318-322, 396-450` | 谱系矩阵没有 Qwen3.5 混合线性注意力、Gemma4、Decision-8B（本机 4 个里的 3 个） | 补行；"同骨架"结论显式排除混合架构 |
| P1-13 | `tuning.html:341-371` | 20 项矩阵缺本机关键项：`--kv-cache-memory` 固定 KV、单 batch CUDA Graph 捕获、`--enforce-eager` 基线、按模型的 `max-num-batched-tokens` / `--trust-remote-code`、两个 vLLM 环境（0.35 / 0.36 nightly） | 这些恰好是本机 16GB 上 9B 能跑的关键，建议补进矩阵 |
| P1-14 | `tuning.html` / `kvcache.html` 结构 | 长页（136KB / 43KB）无 `details` 折叠；附录 B（评测自动化路线图，~140 行）与 kvcache §7（面板改造建议，~1/4 页）属项目计划而非知识 | 计划类内容移到 `notes/` 或折叠；20 节加"按目标找参数"索引 |
| P1-15 | `docs/*.html` 长页 | `arch` / `model` / `models` / `kvcache` / `quant` 无页内 TOC（`study`/`tuning`/`pd`/`strata` 有）；阅读 1,200–2,000 行的页面困难 | 统一加 sticky TOC（可直接复用 `study.html` 的 `.toc` 样式） |

### P2（可选优化）

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| P2-1 | 全站 | 无 `<meta name="description">` | 每页补一句摘要 |
| P2-2 | `title` | 模板不统一：`概览 · LLM 推理基础` / `/study · KV Cache 诊断` / `/study/strata · …` / `部署管理 · vLLM 控制台` | 统一 `页面名 · 分类 · vLLM 控制台`；`kvcache`/`strata` 的 `/study` 改回 `/study/kvcache`、`/study/strata` |
| P2-3 | 全站 | 每页内联 CSS 8–33KB（总 ~150KB），导航/主题/字体重复；无共享样式表 | 抽 `docs/assets/base.css`（需同步 `check_static_site.py` 白名单） |
| P2-4 | `study.html` §7 | "猜错就回退 / 收益≈接受 token 数" 略简化；未提 target 重采样、draft 成本、接受率 | 补一句准确表述 |
| P2-5 | `study.html` §5/§6 | 顺序：§5 账本已消费 FP8，§6 才讲量化；§8 重述 §3；`18 GB`（应为 18 GiB≈19.3 GB）与 `10.71 GiB` 混用 | 量化前移；单位统一 GiB（或都写 GB 并换算） |
| P2-6 | `kvcache.html:299` | "启用 prefix caching 时保留 1 个 null block" — V1 BlockPool 无论是否开缓存都保留 null block | 修正措辞（待源码复核后改） |
| P2-7 | `models.html:494-495` | "高出一个数量级 / ×53 → 22.6ms" 与 `arch.html:513`（3.5–4.5×）矛盾，×53 也算不出 22.6 | 统一口径 |
| P2-8 | `quant.html` | 1223 行重图表围绕 135M 旁实验，与 study §6 重复，缺"位宽切换"手感 | 压缩并链接 study；保留方法论附录 |
| P2-9 | `systemone.html:91-95` | 讲"为什么快"时只给结构性论证，可以再补一个"同一题面 N 个输出 token 的耗时分解"数值例子（可与 eval 决策对照页互相锚定） | 可选 |
| P2-10 | `docs/data/*.json` | 数据文件缺少统一 `snapshot_at` / `model` / `vllm_version` 头部；`arch.json` 有 `generated_at`，`kvcache.json` 有 meta，其他没有 | 统一元数据，页面页脚显示"快照时间" |

## 4. 建议路线

**第 1 步（半天内，低风险，只改文案/数字）**
修 P0-5（TFLOPS 85→176.5）、P0-11（2N MAC）、P0-6（135M 当前部署）、P0-7（study 状态表+加 Decision 行）、P0-8（deploy 拓扑补 :8004）、P1-4（prefix 指标名）、P1-6（wsl-setup 路径）、P2-2（title 模板）、P2-1（meta description）。

**第 2 步（1–2 天，口径统一）**
- 给所有"本机 / 当前 / 现网"表述加**快照日期 + 模型名**，或改成数据驱动；
- 运行 `python3 deploy/export_static.py` 刷新快照，使静态站与现网一致（注册表 4 模型、Decision 健康、overview 等）；
- `arch.html` / `models.html` 去掉 135M 静默回退（缺数据时显示"—"），`wBytes` 读 registry 的量化信息；
- `model.html` 增加 Decision-8B 的渲染/说明分支（或显式引导 systemone），`arch`/`models` 识别决策模型不走 ITL/KV。

**第 3 步（2–4 天，内容与结构）**
- 补三块知识缺口：采样策略、注意力核心数学、评测方法论；
- 长页统一加 TOC；把 tuning 附录 B / kvcache §7 的计划类内容移入 `notes/`；
- 抽公共 `docs/assets/base.css`；统一 GiB/GB 与数字格式；
- 与 `notes/PAGE_DYNAMICS_PLAN.md`（12-15 的动效方案，尚未实施）合并排期，避免重复造轮子。

## 5. 复核方式

```bash
cd /mnt/c/Users/admin/Documents/llm-study
python3 scripts/tools/check_static_site.py                # 当前 35 passed / 6 warnings / 0 failures（新增 4 项页面规范校验）
python3 scripts/tools/test_official_mapping.py           # ALL PASSED
# 现场状态（只读）
curl -s http://127.0.0.1:8000/study/api/models | python3 -m json.tool | head
curl -s http://127.0.0.1:8000/study/api/model  | python3 -c "import json,sys;d=json.load(sys.stdin);print(d.get('name'),d.get('model_type'))"
# 抽查：
grep -n 'GPU_TFLOPS' docs/models.html
grep -n '135M' docs/tuning.html | head
grep -n '8001\|8004' docs/deploy.html | head
```

---

## 6. 整改记录（2026-12-18 晚，按本路线实施）

> 实施环境：WSL root，持有 runtime lease（页面审查整改，`--allow-busy` 续租），gateway 已重启使新路由生效；提交后本地 main 快照见 `git log`。
> 验证：`check_static_site.py` = 35 passed / 6 warnings / 0 failures（含第二轮新增的 4 项页面规范校验）；发布副本 `--published` = 36 passed / 3 warnings / 0 failures；`test_official_mapping.py` = ALL PASSED；12 页 headless 渲染无新报错；锚点检查 0 缺失；`docs/index.html` 与 `study.html` 一致。

### 6.1 已实施（对应用户要求的第 1/2/3 步）

**第 1 步（文案/数字）**

| 位置 | 改动 |
|---|---|
| 全部 13 页 | `<title>` 统一为「页面 · 分类 · vLLM 控制台」；补 `<meta name="description">` |
| `study.html` / `index.html` | KV 状态更新为 2026-12-18（4 模型，Decision 运行、其余离线）；补 Decision 行；`block_size` 区分 SmolLM2=64 与 Qwen3.5=576；18 GB → 18 GiB（≈19.3 GB）；94% 口径加限定；新增 §9 采样策略（总结顺延为 §10，TOC 同步） |
| `tuning.html` | 顶部加基线说明（本页=2026-12-09 SmolLM2-135M 历史快照；4 模型当前状态）；`--gpu-memory-utilization 0.50–0.60` 加「不要照搬到 9B」警告；`prefix_cache_hit_rate` 改为两个 counter；20 项矩阵后补当前 16 GB 关键项；附录 B 折叠为 `<details>` |
| `kvcache.html` | 顶部历史实验横幅；null block 说明改正（V1 BlockPool 始终保留）；「四舍五入就是 0.0%」表述改正；§7 折叠；`wsl-setup/` 路径改为 `scripts/tools/` 与 `data/` |
| `quant.html` | 版本说明（135M 实验 vs 9B FP8/0.8B bf16）；`:8002` 状态更正；W4A16 行把 NVFP4 拆出；旧 workspace 路径与 `quant_data.json` 路径修正；新增 §0 精度基础 |
| `models.html` | `GPU_TFLOPS` 85 → 176.5；「2·N 次 MAC」→「约 N 次 MAC（2N FLOPs）」；MQA 判定；LADDER 135M 标历史；结论段改为当前模型动态计算；量化字节读 `launch.quantization`（FP8=1 B）；`breakdown` 缺失时区分「接口不可用 / 无分解数据」 |
| `arch.html` | 端到端拓扑改 `:8001–:8004` + 0.36 nightly；Decision 顶部提示（不适用 prefill/decode/ITL）；权重字节按量化；层数、122 linear 等硬编码动态化；KV 容量缺失显示 —（不再默认 180224）；135M 仅作显式占位示例；新增注意力数学小节（QKᵀ/√d、mask、softmax、PV、online softmax、MHA/GQA/MQA/线性注意力） |
| `deploy.html` | 4 模型、`:8004`、0.36 nightly；三组显存互斥说明与确认文案 |
| `pd.html` | 本机结论更新（显存已被一组模型占满）；补 chunked prefill / continuous batching 与 P/D 分离的边界 |
| `eval.html` | 新增「评测方法」节：两套体系、三种 runner、默认口径、官方分来源、样本量、可复现性（决策对照数据来源说明） |
| `model.html` | Decision 模型判定：verdict/对比表/notes 改为双向 readout、无自回归 decode，并链接 SystemOne 与评测对照 |

**第 2 步（口径统一）**

- `deploy/export_static.py` 重跑：`models.json` 为 4 模型、`model.json` 为 Decision-8B（带 breakdown）、`metrics.json`/`health.json`/`v1-models.json`/overview 等已刷新到 2026-12-18；
- 页面里「当前」状态加了快照日期；tuning/kvcache/quant 的旧实验全部明确标注历史；
- 135M 回退：`arch.html` 数据源文字显式标注「占位示例：内置 SmolLM2-135M 常量」；`models.html` 区分接口失败与无 breakdown；KV 默认值不再注入（—）；
- 量化字节：`arch.html` 与 `models.html` 读取 `/study/api/models` 的 `launch.quantization`（FP8 → 1 B/参数）；
- Decision 模型：`model.html` 有判定与说明分支，`arch.html` 有显著「本页自回归分析不适用」提示，`models.html` 的 ITL 缺失改为明确说明（不是跨模型混算）。

**第 3 步（内容与结构）**

- 三块知识缺口：采样策略 → `study.html §9`；注意力核心数学 → `arch.html` 新节；评测方法论 → `eval.html #method`；
- TOC：`arch` / `model` / `models` / `kvcache` / `quant` 补齐（新增锚点 id），`study` 的 TOC 同步新增 §9；
- 计划类内容：tuning 附录 B、kvcache §7 折叠为 `<details>`（保留原锚点，不丢链接）；
- 公共 CSS：新增 `docs/assets/base.css`（13 页完全一致的 12 个 token + `box-sizing`），13 页改为 `<link>` + 删除重复定义；`eval.html` 独有 `--orange` 保留；网关新增 `/assets/base.css` 与 `/study/assets/base.css` 路由（`server/gateway.py`），已重启验证 200；
- GiB/GB：study 的 18 GB → 18 GiB（≈19.3 GB）；tuning 的 GiB 用法保留（原本正确）。

### 6.2 第二轮结束时的剩余 TODO（第三轮已清零，明细见 §6.4）

第二轮结束时列出的剩余项——重复内容治理、tuning 矩阵缺项与按目标索引、tuning 附录 B / kvcache §7 搬移、三组命中率口径、旧 runbook 参数、quant 长页压缩、systemone 数值示例、公共 CSS 只抽 token、study §5/§6 顺序与 §8 重复、Decision 示例——已在 2026-12-18 第三轮全部处理，见 §6.4。

### 6.3 第二轮整改（2026-12-18 晚续）

- **`model.html` Decision 专用结构图**：新增 `drawMicroDecision()`，画「state/问题/选项一次拼接 → 34 层双向注意力 → Readout 头 → 候选打分」，右侧标注「一次 read / 无逐 token decode / 无增量 KV 池」；`drawMicro` 按其架构分流，`m-blocktitle` 同步。
- **`arch.html` Decision N/A + 实测隔离**：`t4` 动态定量分析与 `t5` roofline 整段隐藏并显示 N/A 说明（`dec-na1/2`），verdict 改为决策模型说明；`data/arch.json` 的实测（来自 SmolLM2-135M）仅在当前模型是 SmolLM2-135M 时使用，其余显示「不匹配、不混用」提示。
- **`models.html` 谱系补全**：`MODEL_ROWS` 追加当前注册表 4 个模型（Qwen3.5-9B / Qwen3.5-0.8B、Nemotron-3.5-Bolt-E2B、Nemotron-3.5-Decision-8B），计数 18、筛选标签 5–30B；修掉「基线行借用当前模型」的 bug（135M 行改静态），LADDER 同样改静态并补 9B 行。
- **`study.html` 投机解码表述**：改为「target 验证最长匹配前缀，首个不一致位置由 target 重采样（每步至少 1 token），被拒绝的草稿与 KV 一起丢弃；收益 = 前进 token 数 − 草稿/验证开销」。
- **快照 metadata**：`deploy/export_static.py` 给所有 dict 快照写入 `_snapshot {at, source, generated_by, model}`；`runtime.js` 静态模式读取 `data/models.json._snapshot`，更新「静态快照 · 时间」badge，并在页面 `<footer>` 追加快照时间。
- **自检**：`check_static_site.py` 新增四项规范校验（base.css 存在、meta description、标题模板、base.css 引用）。当前 = **35 passed / 6 warnings / 0 failures**；发布副本 = 36 / 3 / 0；`test_official_mapping.py` ALL PASSED；12 页 headless 渲染验证：Decision N/A 生效、模型谱系 18/18、Decision 微结构图、footer/badge 快照时间均出现。

### 6.4 TODO 收尾（2026-12-18 第三轮）

**计划类内容真正移出**
- `tuning.html` 附录 B → `notes/TUNING_EVAL_ROADMAP.md`；`kvcache.html` §7 → `notes/KVCACHE_PANEL_PLAN.md`（原样转 markdown，页面保留 `#roadmap` / `#t7` 锚点与一行说明；不再用 `<details>` 折叠）。
- `notes/PAGE_DYNAMICS_PLAN.md` 增加与两份移出计划的交叉引用（共用 `/study/api/bench` 数据的排期关系）。

**tuning.html**
- 总览矩阵补到 **26 项**：21 KV 固定池、22 CUDA Graph 只捕 batch=1、23 `--enforce-eager` 基线、24 按模型 `max-num-batched-tokens` / `max-num-seqs`、25 `trust-remote-code`、26 双 vLLM 环境（0.35.0 / 0.36 nightly）；删掉原来的「20 项之外」补充 note。
- 新增「按目标找参数」索引（TTFT / 单流 ITL / 吞吐并发 / OOM / 长上下文 / 首字抖动 —— 对应章节链接）。
- KPI「前缀缓存命中」标注 2026-12-09 · 135M 日志累计；§3 增加三组命中率（79–85% / 76.8% / 0.0685%）的 counter 口径说明；`04-serve.sh` 全部指向 `server/model_registry.json` + `scripts/start-model.sh`；三套参数块前加「只适用于 135M 基线，9B 照抄会 OOM」警告。

**kvcache.html**
- 全文 `现网` → `实验时`（:8001 快照口径）；KPI 标「实验时 :8001」；新增三组命中率口径 note 与 §8「历史复现命令，不要照抄去起 9B」note。

**study.html**
- 交换 §5/§6：现在是 **5 · 量化 → 6 · 显存账本**（TOC、标题、锚点同步）；账本卡片与 §8 内链专题页；lead 增加「概览=概念/快照，深挖在 tuning/kvcache/quant」的分工说明，量化节末尾链 `/study/quant`。
- §8 去重：删除与 §3 重复的并发表，只保留「KV × 长度」与「KV 池 ÷ 上下文」两条公式 + 指向 §3 的链接。

**quant.html**
- §E 加「历史实验，不要照抄到当前 9B」警告与当前 9B / Decision 的 registry 参数。
- 新增「位宽切换」小工具（BF16 / FP8 / INT4 按钮；9.65B 参数、1.2 GB KV、672.3 GB/s；默认 FP8 输出 9.65 GB 权重、≈10.85 GB 总账、14.36 ms/token、69.65 tok/s 理论上限；忽略 KV 读取/kernel 开销）。
- C/D 两个 135M 方法学图表节的整段折叠为 `<details>`，目录标注「折叠」；新增脚本在点击目录/带 hash 进入时自动展开（实测 `quant.html#drift` → `details.open`）。E 的 runbook 另加历史警告。
- 顶部链 `/study#s5`（概览 §5 概念与当前部署）。

**systemone.html**
- 新增「本机实测示例（2026-12-18）」：经 `:8000/v1/systemone → :8004` 的真实请求（state=账单诉求，3 个问题：choice / noul / score，492 input tokens）；真实返回 `action.choice=request_for_info (0.665)`、`needs_review.noul=0.245`、`risk.score=0.530`、`usage={input_tokens:492, output_tokens:3}`；预热后 3 次耗时 **72.5 / 99.8 / 99.6 ms**（首次冷启动 286 ms）；附 chat 生成的量级对比（9B 单流 18 ms/token，N=100 ≈ 1.8 s / N=300 ≈ 5.5 s）与复现方式。这也补上了 Decision 的真实 tokenizer/打分示例。

**数据 / 运行时**
- `deploy/export_static.py` 的 `_snapshot` 追加 `vllm: {default, main_env}`：默认路由 `/version` = `0.36.0rc1.dev146+g5807f6957`，主环境 `/opt/venv` vllm = `0.35.0`；并修正 total_bytes 用写后文件大小。`runtime.js` 的静态 badge title 显示这两个版本。
- `eval.html` 的旧 `wsl-setup/eval_runs/` → `data/eval_runs/`；手动启动命令 → `server/eval_server.py` 与 `data/logs/eval.log`。

**公共 CSS 再抽取（base.css 0.5 KB → 2.9 KB）**
- 新增共享：`body`（统一 14px/1.65）、`a`、`.wrap`（eval 保留 1280 宽例外）、`nav.tabs` 全套（sticky / z-index 60 / overflow-x auto / brand / 链接 / hover / active / `.sp` / 隐藏滚动条）、`.spacer`、`.mono`、`h2 .en`、`h2 .hint`、`.note b`、`table`、`tr:last-child td`、`.tablecard`、`.kpi`（及 `.val small` / good / warn）、`div.toc` 胶囊目录（只匹配 `div.toc`，**不影响 tuning 的 `aside.toc` 侧栏**）、`footer`。
- 各页删除对应重复规则（每页 14–25 条 top-level rule）；页面独有/变体规则保留；截图抽查 study / tuning / kvcache / quant 布局正常。

**校验**
- `check_static_site.py` = **35 passed / 6 warnings / 0 failures**；发布副本 `--published` = **36 / 3 / 0**；`test_official_mapping.py` ALL PASSED；`index.html == study.html`。
- 12 页 headless 渲染通过；锚点检查 0（仅 eval 的 hash-router `#/overview` 被脚本误报，非页面锚点）；`quant.html#drift` 自动展开确认；tuning 26 行 / kvcache stub / systemone 示例 / quant 位宽输出 / study 顺序均出现在渲染 DOM。
- 快照元数据实读：`_snapshot = {at: 2026-12-18T22:22:42+08:00, source: /study/api/models, model: nemotron-3.5-decision-8b, vllm: {default: 0.36.0rc1.dev146+g5807f6957, main_env: 0.35.0}}`。

**未做（明确保留）**
- `notes/PAGE_DYNAMICS_PLAN.md` 的动效/模拟器仍未实施；采样策略仍在 study §9（未新开 `/study/sampling` 页）；P2-8 的「压缩」以折叠 C/D 实现，未删除 135M 实验数据。

