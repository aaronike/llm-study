# 会话交接文档（SESSION HANDOFF）

> 仓库：`C:\Users\admin\Documents\llm-study`（WSL：`/mnt/c/Users/admin/Documents/llm-study`）
> 交接时间：**2026-12-10 19:35（Asia/Shanghai）**；接手续作更新：**2026-12-10 21:16**（见 §1 末行、§5.2-9/10、§5.3-12、§6）
> 读者：在新会话 / 新目录里接手的开发者或 agent。
> 目标：**读完这一篇 + 跑一遍第 2.5 节的自检命令，即可恢复全部上下文并继续开发。**
> **2026-12-18 页面整改**：审查与整改见 `notes/PAGE_REVIEW_2026-12-18.md`（§6 是整改记录与后续清单）。当前在跑的是 :8000/:8010/:8080 + **:8004 Decision-8B**；:8001–8003 离线。静态站已重新导出（注册表 4 模型）。下文 §0 运行表仍是 2026-12-10 的状态，冲突时以审查记录为准。

---

## 0. 一分钟恢复上下文（TL;DR）

**项目是什么**：在 Windows 11 + WSL2 上用 vLLM 跑本地大模型，配一套「网关 + 监控页 + 对话页 + 评测控制台」，
页面可导出为纯静态站部署到 GitHub Pages。模型权重在 `/models`，**不在本仓库**。

**当前在跑什么**：

| 端口 | 服务 | 状态 |
|---|---|---|
| `:8000` | `server/gateway.py` 网关（页面 + `/v1` 多模型路由 + `/study/api/*` + `/api/*` 透传） | 运行中 |
| `:8010` | `server/eval_server.py` 评测后端（lm-eval 0.4.13 + native runner，78 个历史 run） | 运行中 |
| `:8080` | `server/chat_ui.py` 对话页（经网关转发） | 运行中 |
| `:8002` | vLLM `qwen3.5-0.8b`（ctx 4096，bf16） | 运行中 |
| `:8003` | vLLM `nemotron-3.5-bolt-e2b`（ctx 4096，bf16） | 运行中 |
| `:8001` | vLLM `qwen3.5-9b`（FP8，ctx 2048） | **离线**（显存不够，需先停 8002/8003 才能恢复） |

**三条恢复命令**（WSL root）：

```bash
cd /mnt/c/Users/admin/Documents/llm-study
bash scripts/start-services.sh                      # 起 gateway/chat/eval
bash scripts/start-model.sh qwen3.5-0.8b            # 起 0.8B（:8002，约 2.5 分钟）
bash scripts/start-model.sh nemotron-3.5-bolt-e2b   # 起 Nemotron（:8003，约 2.3 分钟）
```

**先看这 5 个文件/入口**：

1. `README.md` —— 项目总览、目录结构、快速开始、GitHub Pages 部署、FAQ；
2. 本文件第 2 节 —— 当前状态与启停；
3. 本文件第 3 节 —— 12 条关键决策与踩坑（**最容易重复踩的坑都在这里**）；
4. `notes/EVAL_RESULTS.md` —— 评测方法、runner 差异、3 模型 × 13 测试集完整结果；
5. `http://localhost:8000/study` 与 `http://localhost:8000/study/eval` —— 实时状态与评测总览。

---

## 1. 会话时间线（2026-12-09 18:56 ~ 12-10 19:35）

### 12-09：从零安装 WSL + vLLM → 监控页面体系

| 时间 | 事件 |
|---|---|
| 18:56 | 用户提问：当前环境能否连入 WSL、用 vLLM 跑一个 0.1B 开源模型？ |
| 19:00–19:10 | 环境探测：机器**一个 WSL 发行版都没有**、HuggingFace 直连超时、PyPI 直连慢、账户非管理员。从 USTC 镜像下载 Ubuntu 24.04 WSL rootfs（`ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz`，356,739,129 B，SHA256 `8251e27f…`），用 `wsl --import` 导入为 `Ubuntu-24.04`——**无需管理员权限**，也绕开首次启动交互式建用户 |
| 19:10–19:25 | apt 换 USTC 源 → 装 python3-venv → `/opt/venv` + pip 清华源 → **vLLM 0.35.0**；验证 GPU 直通（`/dev/dxg`、`nvidia-smi` 看到 RTX 4070 Ti SUPER） |
| 19:09–19:35 | 经 `hf-mirror` 下载 `SmolLM2-135M-Instruct`（269MB），`vllm serve` 起 `:8001`；`/health` 200、`/v1/models`、`/v1/chat/completions` 全通 |
| 19:30–19:40 | 吞吐异常（38–49 tok/s）：定位到**游戏 `yysls.exe` 占用 93.7% GPU**（WDDM 抢占）。关闭后 8 并发 **2477 tok/s、TTFT 24ms、ITL 2.3ms**，链路正常 |
| 19:40–19:55 | 生成整体架构页 → 部署到 `:8000/study`，补充 TTFT/ITL/KV/GPU 等监控指标与页内 benchmark → **gateway `:8000` + chat `:8080` 成形** |
| 21:37–00:30 | 模型结构介绍页（`model.html`）：动态结构图、点击模块看细节、真实 tokenizer 示例；`study` 加顶部导航 |

### 12-10：教学页面 → 9B 部署 → 评测系统 → 调优 → 多模型 → 目录重构

| 时间 | 事件 |
|---|---|
| 00:29–01:35 | 模型介绍拆独立页；换成动态结构图；提出「BF8 量化」问题 → 引出量化页 |
| 01:47 | 用户要求多 subagent 并行做 5 件事：模型谱系页、算子级架构页、调优手册页、KV Cache 归零诊断、量化逐层漂移 |
| 02:06–02:33 | 5 路交付：`models.html`(02:06)、`arch.html`(02:14)、KV 诊断(02:18)、`tuning.html`(02:23)、`quant.html`(02:33) |
| 02:34 | 用户：**下载部署 Qwen3.5-9B 并跑评测**，要专门的评测页，支持多个主流评测集，分数尽量接近官方 |
| 02:40–03:00 | 下载 18GB bf16 的 9B → 16GB 放不下 → **在线 FP8 W8A8（`fp8_per_tensor`，262 个 linear 层）**，驻卡 10.71GiB；ctx 8192/4096/3072 均因 KV cache 不足失败，最终 2304 可用（`--enforce-eager`） |
| 03:00–03:41 | 评测后端 `:8010` + `eval.html` 交付：lm-eval 0.4.13 + 自研 **native runner**（补 chat-completions 不支持 loglikelihood 的选择题任务）；9B 首轮：C-Eval 74.0、MMLU-Pro 48.0、IFEval 74.0 |
| 06:15–07:09 | 用户问「调优 TPS 可以做哪些事」→ 系统调优：**CUDA Graph（仅 batch=1）单流 22.8→55.0 tok/s、TTFT 1608→185ms**，4 并发 89 tok/s；MTP / n-gram / FP8-KV / 全量图均因显存或 Ada 限制不可用；`--kv-cache-memory=1.2G` 固化；评测提速约 3 倍（1.44→0.49 s/题）；07:08 9B C-Eval 50 题 78.0% |
| 11:00–11:45 | 评估 `VLLM_WSL2_ENABLE_PIN_MEMORY=1`：A/B 实测**无收益，不启用**（默认关闭） |
| 12:03–12:23 | 用户要求多模型部署 + 模型页按实际部署动态渲染 → 停 9B；`:8002` 0.8B、`:8003` Nemotron 双实例上线（合计 **15.9/16.4 GiB**）；各跑 C-Eval/MMLU-Pro 100 题；页面加官方分补充与「多模型」导航 |
| 12:50–13:17 | 评测页 v2 重构：**总览矩阵**（模型 × 测试集 + SOTA 对照）、测试集说明弹窗、单模型细节页/逐题样本；`eval.html` 13:14 重写完成 |
| 13:26–15:57 | 用户「把其他测试集都跑一下，尽可能多开发」→ 打通 7 个 loglikelihood 类任务（`apply_chat_template=false` + `lm_eval_completions`）；修 Nemotron tokenizer 显式路径；补 `math_verify`/`antlr4`；处理 hf-mirror 429 退避；最终 **13/17 测试集可跑、78 个 run（58 done / 14 error / 6 cancelled）** |
| 18:37 | 分析「Nemotron 为什么在常识类不如 0.8B」（知识/指令微调 vs 通用语言建模的取向差异） |
| 18:41 | 用户问：当前站点能否作为静态页面直接部署到 GitHub？ |
| 19:13–19:35 | **目录重构**：所有资源迁移到新目录 `llm-study/`；按 `docs/ server/ data/ scripts/ deploy/ assets/ notes/` 分层；页面业务数据抽离为 `docs/data/*.json` + `docs/assets/runtime.js`（前端环境自适应）；gateway 增加只读静态路由；服务以新路径重启；本交接文档、README、评测文档、Git 仓库与 Pages 工作流在此阶段产出 |
| 20:20–20:50 | **接手续作**（新会话）：① 修 `eval_server.py` 模型预设为真实部署（8002/8003/8001 + 本地 tokenizer 路径）；② 修官方分错配（有 card 的模型不再回退 9B 官方分，写入与读取两条路径一起改，历史 run 读取时重算）；③ 新增 `scripts/tools/check_static_site.py` 静态站 smoke 校验并接进 `pages.yml` 前置 job；④ 重新导出 `docs/data/*.json` 快照 |
| 21:10–21:16 | **上线 GitHub Pages**：用户推送 `main` → `aaronike/llm-study`（public）→ `check` + `deploy` 两 job 全绿 → <https://aaronike.github.io/llm-study/> 可访问；随后发现 `/api/models` 无静态映射导致线上误报「模型端点均不可用」，补 `model-presets.json` 快照并重新部署，headless Chrome 实测徽标「◐ 静态快照」、三预设可见 |
| 21:20–21:45 | **页面重构（用户需求）**：① 概览页 `/study` 从「实时指标监控」改为**大模型推理基础知识**（prefill/decode、TTFT·ITL、KV Cache、批处理、显存账本、量化、投机解码、上下文代价），不再含任何指标/图表；② 新增 **部署管理页** `/study/deploy`：三个模型卡片（健康状态、ctx、精度、KV 预算、参数量、权重体积）+ 一键启停（复用 `scripts/start-model.sh`）、点卡片切换下方 KPI/曲线/raw/压测的**所属模型**；③ 网关支持 `?model=` 参数化采样（每 2 秒对所有健康实例各抓一次，速率/峰值按模型分开）与 `GET|POST /study/api/deploy`（同一时刻只允许 1 个部署任务）；④ 9 页导航统一加「部署管理」，`runtime.js` 的 `PAGE_MAP`/`API_MAP` 与静态快照同步，`check_static_site.py` 纳入 deploy.html/deploy.json |
| 12-15 21:40–22:20 | **部署条目收尾（用户需求）**：① 依赖后端的部署管理页移到**导航最后**；导航里的 `API` 链接（`/docs`，同样需要后端）移除，只在部署页页脚保留；② 部署页**不再发布到 GitHub Pages**：`pages.yml` 把 `docs/` 拷到 `_site/` 时剔除 `deploy.html` + `data/deploy.json` 并跑 `check_static_site.py --published`；③ `runtime.js` 新增 `data-live-only` 静态过滤：静态模式移除导航项/概览入口卡/正文链接/页脚提示（入口计数 7→6），`PAGE_MAP` 去掉 `/study/deploy`、`API_MAP` 去掉 `/study/api/deploy`，`export_static.py` 不再导出 deploy.json；④ `check_static_site.py`：解析 `<a>` 需带 `data-live-only`（支持祖先元素标记）、新增 `--published`；新增 `scripts/tools/cdp_static_publish.py`（headless Chrome 在发布产物上验收 16/16）；`cdp_deploy_page.py` 去掉 `--static` 并断言部署管理在导航最后；⑤ 部署页在模型 `healthy=false` 时不轮询 `/metrics`，消除 503 console 噪声 |

---

## 2. 当前部署状态（以 2026-12-10 19:30 实测为准）

### 2.1 模型实例

| 实例 | 端口 | 模型路径 | 状态 | 启动参数要点 | 显存 / KV |
|---|---|---|---|---|---|
| `qwen3.5-9b` | 8001 | `/models/Qwen3.5-9B`（18GB bf16） | **离线**（需腾显存后恢复） | ctx **2048**、`fp8_per_tensor`、`max-num-batched-tokens 512`、`max-num-seqs 4`、`gpu-memory-utilization 0.90`、`--kv-cache-memory=1200000000`、`-cc '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}'` | 权重 ≈10.71GiB；单流 ≈55 tok/s |
| `qwen3.5-0.8b` | 8002 | `/models/Qwen3.5-0.8B`（1.7GB bf16） | 运行中 | ctx 4096、`max-num-seqs 4`、`gpu-memory-utilization 0.18`、`--kv-cache-memory=600000000` | 增量 ≈2.7GiB；KV 20,239 tokens（4096 ctx 并发 4.94×）；启动 ≈155s |
| `nemotron-3.5-bolt-e2b` | 8003 | `/models/Nemotron-3.5-Bolt-E2B-BF16`（9.7GB） | 运行中 | ctx 4096、`max-num-seqs 4`、`gpu-memory-utilization 0.62`、`--kv-cache-memory=1000000000` | 增量 ≈11.6GiB；KV 53,143 tokens（并发 12.97×）；启动 ≈140s（含 inductor 编译 37s） |

- 双实例合计实测 **15,886–15,956 MiB / 16,376 MiB（≈97%）**，余量约 420–470MiB，含 4 轮 100 题评测无 OOM。
- **结论**：16GB 卡上「9B」与「0.8B + Nemotron」二选一，不能共存。
- 模型启动日志：`/models/.run/vllm-qwen08.log`、`/models/.run/vllm-nemotron.log`；pid：`/models/.run/*.pid`。
  早期 9B 日志：`/root/vllm-qwen.log`（历史，旧 workspace 时期）。

### 2.2 控制台服务

| 服务 | 端口 | 入口 | pid / 日志 | 健康检查 |
|---|---|---|---|---|
| gateway | 8000 | `http://localhost:8000/study` | `data/logs/gateway.pid` / `data/logs/gateway.log` | `GET /health`、`GET /study` |
| eval | 8010 | `http://localhost:8010/api/health` | `data/logs/eval.pid` / `data/logs/eval.log` | `GET /api/health`（返回 lm-eval 版本、runs 数） |
| chat | 8080 | `http://localhost:8080` | `data/logs/chat.pid` / `data/logs/chat.log` | `GET /` |

> 注意：开发期间 gateway 可能被反复重启（页面/路由在改），**不要记 pid**，以 `data/logs/*.pid` 和端口探测为准。
> `:8000` 监听 `0.0.0.0`（局域网可访问），`:8010` 监听 `127.0.0.1`。

### 2.3 主要接口

- 网关：`GET /study`（概览：推理基础，无指标）、`/study/deploy`（部署管理：选模型 + 启停 + 该模型指标）、
  `/study/{model,models,arch,tuning,kvcache,quant,eval}`；
  `GET /study/api/metrics`（`?model=<注册名>` 只取该实例，缺省=第一个健康实例）、`/study/api/models`、`/study/api/model`、`/study/api/embed`；
  `GET /study/api/deploy`（注册表+健康+启动参数+当前部署任务+GPU）、`POST /study/api/deploy`（`{"model","action":"start"|"stop"}`，
  后台跑 `scripts/start-model.sh|stop-model.sh`，**同一时刻只允许 1 个部署任务**，并发返回 409）；
  `POST|GET /study/api/bench`（页内压测，body 带 `model` 则压该实例）；
  `GET/POST /v1/*`（按 JSON `"model"` 路由到 8001/8002/8003，未知模型回落到第一个健康实例）；
  `GET /metrics`（vLLM 指标透传）；`/api/*` 透传到评测后端 8010。
- 指标采样：sampler 每 2 秒对**所有健康实例**各抓一次 `/metrics`，按模型分别维护 `SNAP_BY_MODEL` /
  `HISTORY_BY_MODEL` / 速率与 kv_peak 状态（切换模型不会混算两个实例的 token 计数）。
- 评测后端：`GET /api/tasks`、`/api/benchmarks`、`/api/overview`、`/api/runs`、`/api/runs/<id>`、
  `/api/runs/<id>/log?tail=N`、`POST /api/runs`、`POST /api/runs/<id>/cancel`、`GET /api/health`。
  **同一时刻只允许 1 个 run**（并发提交返回 409）。
- 对话页：`GET /`、`GET /api/models`、`POST /api/chat`。

### 2.4 启停与 9B 切换

```bash
# 全部在 WSL root 下、仓库根目录执行
bash scripts/start-services.sh                 # 幂等：已起则跳过
bash scripts/stop-services.sh
bash scripts/start-model.sh <name>             # name: qwen3.5-9b | qwen3.5-0.8b | nemotron-3.5-bolt-e2b
bash scripts/stop-model.sh  <name>

# 恢复 9B（必须先停两个小模型）
bash scripts/stop-model.sh qwen3.5-0.8b
bash scripts/stop-model.sh nemotron-3.5-bolt-e2b
bash scripts/start-model.sh qwen3.5-9b
```

启动参数以 `server/model_registry.json` 为唯一事实来源（`start-model.sh` 从中读取）。

### 2.5 状态自检（建议每次接手先跑）

```bash
# WSL root
cd /mnt/c/Users/admin/Documents/llm-study
curl -fsS http://127.0.0.1:8000/health && echo OK-gateway
curl -fsS http://127.0.0.1:8010/api/health; echo
curl -fsS http://127.0.0.1:8002/v1/models; echo
curl -fsS http://127.0.0.1:8003/v1/models; echo
curl -s http://127.0.0.1:8010/api/overview | head -c 300; echo
ls data/logs/; tail -n 20 data/logs/eval.log
```

Windows 侧可直接打开 `http://localhost:8000/study` 与 `http://localhost:8000/study/eval` 复核。

---

## 3. 关键决策与踩坑（12 条，按重要度排序）

### 3.1 WSL 没有发行版 → 用 `wsl --import` 导入 Ubuntu 24.04
- 现象：`wsl -l -v` 为空；机器上只有一个 22.04 空壳目录；账户非管理员，安装 Store 版 Ubuntu 不可行。
- 解决：从 USTC 镜像下载官方 WSL rootfs（`ubuntu-noble-wsl-amd64-wsl.rootfs.tar.gz`，340MB），
  `wsl --import Ubuntu-24.04 <安装目录> <rootfs.tar.gz>`。导入方式**不需要管理员、不需要交互建用户**（默认以 root 运行）。
- 验证：WSL 内 `/dev/dxg` 存在、`nvidia-smi` 可见 4070 Ti SUPER 即 GPU 直通成功。

### 3.2 HuggingFace 直连超时 → 全程走 hf-mirror，注意 429
- 直连 HF 超时；统一设置：`HF_ENDPOINT=https://hf-mirror.com`、`HF_HOME=/models/.hf`、`HF_HUB_DISABLE_XET=1`。
- 镜像有速率限制（API 约 **1 万次/5 分钟**）：评测批量拉数据集时曾触发 **429 `Rate limited`**，
  处理方式是请求间隔 8s + 429 退避 90s 重试；`hf download` 自带 retry（Nemotron 下载中途 429，25s 后自动成功）。
- C-Eval 有 52 个学科 config，首次加载需 2–4 分钟（之后走 `/models/.hf` 缓存），**不要误判为卡死**。

### 3.3 9B 放不进 16GB → 在线 FP8 W8A8 + 小上下文
- 9B 是 18GB bf16（混合架构：24 层 Gated DeltaNet + 8 层 Gated Attention，带视觉塔，248k 词表），16GB 卡必然 OOM。
- 用 vLLM 在线量化 `--quantization fp8_per_tensor`（262 个 linear 层），**总驻卡权重 10.71 GiB（10,967 MiB ≈ 11.50 GB，含保持 bf16 的 embedding / 视觉塔）**；
  这个 10.71 GiB 是**总量**，不是"FP8 部分"，另外再加 2 GiB bf16 才凑够总账是错的（会与 14,234 MiB 的实测总占用自相矛盾）。
  这也是为什么单流是带宽墙而不是算力墙。
- 上下文只能到 **ctx 2048**（2304 在 eager 下勉强可用，开图后压到 2048）；官方原生 262k 上下文在本机不可用。

### 3.4 `--kv-cache-memory` 是 9B 能起来的关键（不是可选项）
- 现象：`ValueError: No available memory for the cache blocks` / `To serve at least one request with the model's max seq len (3072), (0.26 GiB KV cache is needed…)`。
- 原因：vLLM 先按 `gpu_memory_utilization` 做内存 profiling，9B 权重+激活+图捕获后剩余显存不足以按 max-model-len 分配 KV。
- 解决：显式 `--kv-cache-memory=1200000000`（1.2GiB），日志会明确提示
  `reserved memory for KV Cache as specified by kv_cache_memory_bytes config and skipped memory profiling. This does not respect the gpu_memory_utilization config`。
- **必须知道**：该参数会**绕过 `gpu-memory-utilization`**；双小模型实例同时给这两个参数时，0.18+0.62=0.80 的"预算和"并不构成约束，真正决定显存的是权重+多模态 encoder+图捕获。

### 3.5 CUDA Graph 收益巨大，但「全量图」不稳定且吃 KV 池
9B 实测（同一模型/机器）：

| 配置 | ctx | 单流 tok/s | 4 并发 | TTFT | 结论 |
|---|---|---|---|---|---|
| A 原基线（eager） | 2304 | 22.8 | 59 | 1608ms | 原始配置 |
| B 全量 CUDA Graph `[1,2,4,8]` | 1728 | 55.4 | 142 | 758ms | 吞吐最高，但 10 次尝试失败 4 次（显存余量太小） |
| **C 仅捕获 batch=1** | **2048** | **55.0** | 89 | **185ms** | **已采用**：稳定，KV 池 4568 tokens（2.23×并发），TTFT 最好 |

- 关键洞察：**图和 KV 池要一起调**。B 的 KV 池被图捕获挤到 1871 tokens，4 并发排队，TTFT 反而更差；
  C 把图内存压到最小，KV 池翻倍，TTFT 从 758ms 再降到 185ms。
- 全量图 + `torch.compile` 在 9B 这种混合架构（GDN）上捕获占用远大于纯 Transformer，16GB 挤不下。
- 单流上限（**单位已校正 2026-12-10 21:50**）：FP8 后每 token 要读全部驻卡权重 **10,967 MiB ≈ 11.50 GB（十进制）**，
  ÷ 672.3 GB/s(≈11.5 GB 约为 671.5 亿字节) ≈ **17.1 ms → 58.5 tok/s 理论上限**；实测 55 tok/s → 带宽利用率 **≈94%**。
  - 旧写法「10.7GiB ÷ 672GB/s ≈ 15.9ms → 63 tok/s = 87%」**把 GiB 当 GB 用了**（10.71 GiB 其实是 11.50 GB）。
    15.9 ms 只在「10.71 GB（十进制）」这个前提下成立；结论方向不变（decode 是纯带宽受限、已接近物理上限），但数字用新的。
  **decode 已是纯带宽受限**；不降比特/不加投机解码，单流无法再大幅提升。

### 3.6 MTP / n-gram / FP8-KV / 4-bit 为什么都没用上
| 优化 | 结果 | 原因 |
|---|---|---|
| **MTP 投机解码**（9B 自带 MTP 层） | ❌ 全部 OOM | 额外 draft 头+缓存约 1.5GB，16GB 无余量 |
| **n-gram 投机**（无额外权重） | ❌ OOM | 投机缓存仍需显存 |
| **FP8 KV cache** | ❌ 不可用 | Ada 上 `--kv-cache-dtype fp8` 需要 FA3/FA4（sm90+），只能回退 `TRITON_ATTN`，且混合 mamba 架构不支持 |
| **全量 CUDA Graph + torch.compile** | ❌ 挤不下 | 见 3.5 |
| **4-bit 权重**（理论单流约 120 tok/s） | ❌ 无权重 | Qwen3.5-9B 无官方 AWQ/GPTQ，社区只有 GGUF/MLX，vLLM 混合架构不支持 |
| 多卡 TP/EP | ❌ 单卡 | 只有一张 4070 Ti SUPER |

### 3.7 评测：loglikelihood 类任务必须关 chat template
- 现象：HellaSwag / ARC / Winogrande / TruthfulQA / INCLUDE 等 7 个任务一开始全被 400 拒绝。
- 根因：eval_server 请求默认 `apply_chat_template=true`，走 `local-chat-completions`，而该 runner **不支持 loglikelihood**。
- 修复：改 `"apply_chat_template": false` + `"runner": "lm_eval_completions"`，走 `local-completions` 路径（需 tokenizer）。
- 这是"13/17 测试集可跑"的关键一步。

### 3.8 Nemotron 的 tokenizer 必须显式传本地路径
- 现象：loglik 任务报「无法推断 tokenizer」。
- 根因：`served-model-name`（`nemotron-3.5-bolt-e2b`）无法映射回 HF 仓库名（`nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`）。
- 修复：请求里显式传 `"tokenizer": "/models/Nemotron-3.5-Bolt-E2B-BF16"`。
- 同理：评测 `eval_server.py` 里 8002 的 tokenizer 推断会前缀匹配成 `Qwen/Qwen3.5-9B`（小模型用 9B tokenizer 恰好同源，问题不大，但属于隐患）。

### 3.9 GPQA 拿不到，是 gated 数据集
- GPQA Diamond（`Idavidrein/gpqa`）是 **gated** 数据集，无 HF token 时 1.3–1.7s 内快速失败（14 个 error run 里绝大多数是它）。
- 需要：在 HF 网页登录并同意条款，再配置 `HF_TOKEN`；或换镜像数据集。当前矩阵中 GPQA 列为空。
- 另两个失败：**Global PIQA** 15 万题，lm_eval 加载/评测超过 900s 超时并触发镜像限流（6 个 cancelled run）；**MMMLU / LongBench v2** 因数据集体积与本轮限流策略跳过。

### 3.10 官方分口径：只有 9B 的官方分可用，且不是同一口径
- `data/official_scores.json` = **Qwen3.5-9B** model card 的 26 项官方分；`data/benchmarks_meta.json` = 6 模型对比表与 SOTA。
- `data/official_scores_extra.json` = Qwen3.5-0.8B 官方分（C-Eval 46.4 / MMLU-Pro 29.7，Non-Thinking 行）；**Nemotron 官方 card 没有发布 C-Eval/MMLU-Pro，记 null**。
- **坑**：评测 run 的 `result_rows[].official_score/source/delta` 对 0.8B / Nemotron 仍然是"对 9B 官方分"算的（页面镜像数据里 `official_source` 也显示 `Qwen3.5-9B`），**不可用于这两个模型**；差值请按各自 model card 手算/用 extra 文件。
- 口径差异：官方分是 **thinking 模式 + 官方采样参数**得到，本地是 **0-shot 贪心、thinking=false**；因此系统性偏低是正常的，不是 harness bug。
- 官方表 26 项中约 **16 项 lm-eval 无实现**（BFCL/TAU2/VITA/DeepPlanning/IFEval 之外的指令类、HMMT、LiveCodeBench 等），只能用近似替代（如 Minerva MATH 代替 HMMT），**不可直接比较**。

### 3.11 WSL pinned memory：验证过，没有收益，不启用
- 设 `VLLM_WSL2_ENABLE_PIN_MEMORY=1` 可减少 host→device 拷贝开销（默认关闭）。
- 11:00 做了 A/B：开启后无可见收益，且增加内存占用风险 → 保持默认关闭。不要把它当性能优化项。

### 3.12 桌面 GPU 抢占会制造"玄学故障"
- WDDM 下桌面程序（游戏、Chrome/Edge 硬件加速、Xwayland）会抢占 GPU；曾导致 135M 模型只有 38 tok/s（游戏占 93.7%），
  也导致 9B CUDA Graph 配置"上次能起、这次起不来"（桌面进程抢 1–2GB 显存）。
- 排查顺序：`nvidia-smi` 看占用 → 关掉可疑程序 → 再启动模型；评测/压测前同样要先确认 GPU 干净。

---

## 4. 评测结果矩阵（3 模型 × 13 测试集）

数据来源：`GET http://localhost:8010/api/overview`（2026-12-10 19:21 抓取）+ `data/eval_runs/`。
最新一次成功 run 的分数，单位 %。`n=` 为页面记录的有效样本数；group 类任务（MMLU-Redux / MMLU-ProX / INCLUDE / MATH）
的 `limit` 是"每个子任务/学科的题量"，实际判分条数会放大（明细见 `notes/EVAL_RESULTS.md`）。

| 测试集 | 指标 | Qwen3.5-9B | Qwen3.5-0.8B | Nemotron-3.5-Bolt-E2B | 9B 官方分（仅参考） |
|---|---|---:|---:|---:|---:|
| C-Eval | acc | 78.0 (n=50) | 43.0 (n=100) | 45.0 (n=100) | 88.2 |
| MMLU-Pro | exact_match | 48.0 (n=100) | 15.0 (n=100) | 37.0 (n=100) | 82.5 |
| MMLU（经典 5-shot） | acc | —（未跑） | 51.0 (n=100) | 57.0 (n=100) | —（官方未列） |
| GSM8K | exact_match | —（未跑） | 11.0 (n=100) | 10.0 (n=100) | —（官方未列） |
| IFEval | prompt_level_strict_acc | 74.0 (n=100) | 58.0 (n=50) | 74.0 (n=50) | 91.5 |
| MMLU-Redux | exact_match | — | 51.0 | 62.54 | 91.1 |
| MMLU-ProX（en 子集） | exact_match | — | 14.29 | 20.71 | 76.3（29 语平均，partial） |
| INCLUDE（中文子集） | acc | — | 36.89 | 28.69 | 75.6（44 语平均，partial） |
| Minerva MATH（竞赛数学） | exact_match | — | 0.0 | 0.0 | —（官方 HMMT 83.2/82.9，不可比） |
| HellaSwag | acc_norm | — | 54.0 (n=50) | 30.0 (n=50) | —（官方未列） |
| ARC-Challenge | acc_norm | — | 36.0 (n=50) | 20.0 (n=50) | —（官方未列） |
| Winogrande | acc | — | 64.0 (n=50) | 52.0 (n=50) | —（官方未列） |
| TruthfulQA MC2 | acc | — | 46.75 (n=50) | 38.6 (n=50) | —（官方未列） |

**可对照的差值（只对 C-Eval / MMLU-Pro / IFEval 有意义）**：

| 模型 | 测试集 | 本地 | 官方 | 差值 |
|---|---|---:|---:|---:|
| Qwen3.5-9B | C-Eval | 78.0（n=50） | 88.2 | −10.2 |
| Qwen3.5-9B | MMLU-Pro | 48.0（n=100） | 82.5 | −34.5 |
| Qwen3.5-9B | IFEval | 74.0（n=100） | 91.5 | −17.5 |
| Qwen3.5-0.8B | C-Eval | 43.0（n=100） | 46.4 | **−3.4**（接近） |
| Qwen3.5-0.8B | MMLU-Pro | 15.0（n=100） | 29.7 | −14.7 |

> 注：0.8B 的 C-Eval 只差 3.4 分（0-shot 贪心 vs 官方采样），说明 harness 本身没有问题；
> 9B 的差距主要来自「非 thinking + 小样本 + 官方 thinking 采样口径」，**不能用它判断模型好坏**。
> Nemotron 的 C-Eval 45.0 高于 0.8B，但常识类（HellaSwag/ARC/Winogrande）明显更低——它是偏知识/指令微调的模型，不是通用语言建模模型。

**run 统计**：`data/eval_runs/` 共 **78** 个 run 记录：done 58 / error 14 / cancelled 6；
按模型：0.8B 35、Nemotron 28、9B 15；按 runner：native 45、lm_eval_chat 22、lm_eval_completions 11。
14 个 error 中 13 个是 GPQA（gated），1 个是 Minerva MATH 缺依赖（已修复后重跑成功）；
cancelled 主要是 Global PIQA 超时/手工取消与少量 smoke run。

---

## 5. 已知限制与未完成事项

### 5.1 部署 / 硬件
1. **9B 当前离线**：16GB 卡无法与两个小模型共存；恢复需先停 8002/8003（命令见 2.4）。
2. 9B 上下文只有 **2048**（官方 262k），且为 FP8 在线量化，非原生权重。
3. MTP 投机、n-gram、FP8-KV、4-bit 权重在本机/本 checkpoint 均不可用（原因见 3.6）。
4. 单流 55 tok/s 已达带宽墙（≈94% 的 58.5 tok/s 理论上限），再提升需换 ≥24GB 卡或自量化 4-bit（风险高）。

### 5.2 评测
5. **GPQA 未跑通**（gated，需要 `HF_TOKEN`）。
6. **Global PIQA** 15 万题超时/限流，未跑；**MMMLU / LongBench v2** 本轮跳过（数据集体积大）。
7. 官方表 26 项中约 16 项 lm-eval 无实现（Agent/工具类、HMMT、LiveCodeBench 等），当前 13 个测试集只是可复现子集。
8. 样本量小（n=50/100 或 group 的每科 50），**分数只具方向性，不具统计显著性**；正式结论建议 limit≥数百、GPT 官方口径 thinking 模式。
9. ~~**`eval_server.py` 的 `MODEL_PRESETS` 已过期**~~ → **2026-12-10 20:40 已修复**：预设改为
   `:8002` Qwen3.5-0.8B / `:8003` Nemotron-3.5-Bolt-E2B / `:8001` Qwen3.5-9B（离线态），
   三个 tokenizer 一律写**本地路径**（`/models/...`）。已核实 0.8B 与 9B 的 `tokenizer.json` SHA256 完全相同，
   但仍不再依赖"9B 仓库名"推断，避免端口复用时静默用错模型。
10. **官方分错配已修复（含历史 run）**：`_official_for()` / `official_for_overview()` 现在按模型严格判定——
   有专属 model card 的模型（0.8B、Nemotron），card 没列的任务直接返回"无官方分"，**不再回退成 9B 官方分**；
   历史 run 的 `official_score/delta` 在**读取时**按同一口径重算（`_refresh_official_rows`），
   `data/eval_runs/*.json` 落盘内容保持不可变（符合 §9 "不要手工改旧 run" 的约定）。
   现在页面上只有 5 个格子有官方分：9B × (C-Eval/MMLU-Pro/IFEval)、0.8B × (C-Eval/MMLU-Pro)；Nemotron 全空。
11. GPQA/Global PIQA 的失败 run 仍保留在 `data/eval_runs/` 中（用于追溯，不要当成功结果统计）。

### 5.3 静态站 / 仓库
12. ~~**GitHub Pages 尚未真正上线**~~ → **2026-12-10 21:16 已上线**：`https://aaronike.github.io/llm-study/`。
    仓库 `aaronike/llm-study`（public），`pages.yml` 的 `check` + `deploy` 两个 job 均为 success。
    已用 headless Chrome 实测：8+1 个页面 `mode=static`、徽标「◐ 静态快照」、评测矩阵 13 行 × 3 模型有数
    （3 个模型 / 13 个测试集 / 78 run），`docs/data/*.json` 13 个文件与提交逐字节一致。
    认证走 Windows Git Credential Manager（浏览器登录一次后缓存），WSL 侧无凭据仍不能直接推。
13. `docs/data/*.json` 是**快照**，必须手工 `python3 deploy/export_static.py` 刷新并提交（含 `model-presets.json`）；
    自托管 runner 定时刷新工作流只是模板，runner 尚未安装。
14. 静态模式下压测/发起评测/对话不可用（写操作会被 runtime.js 拦截并提示），这是预期行为。
    另：run 详情/逐题样本（`/api/runs/<id>`、`/samples`）无静态映射，点开只会显示"没有可展示的结果"；
    评测页头部的「评测后端 :8010 在线」「● 实时汇总」等文案取自快照本身，静态模式下措辞略不贴切（已知，可后续统一）。
15. Git 提交身份：本地 `aaronike <aaronike@gmail.com>`；**历史 9 个提交的作者仍是占位**
    `llm-study <llm-study@local>`（已推送，改写需 force push，默认不做）。

### 5.4 运维 / 安全
16. gateway 监听 `0.0.0.0:8000`（局域网可访问），无鉴权；仅在本机/可信网络使用。
17. 旧 workspace `C:\Users\admin\Documents\deepseek-harness\default-workspace\wsl-setup` 仍保留全部历史产物（页面、截图、157 个 eval 文件、日志、一次性脚本），**新仓库是唯一权威**，旧目录只作追溯，不要再在那里改代码。
18. `scripts/archive/` 是历史一次性脚本（编号 01–28 等），只供追溯，不要直接执行（路径/参数已过时）。
19. `data/logs/`、`*.pid`、`data/eval_runs/**/*.log` 按 `.gitignore` 不提交；换机器接手时日志需重新生成。
20. 模型权重不在仓库内，克隆仓库后必须自行准备 `/models`（约 30GB）与 `/opt/venv` 环境。

---

## 6. 下一步建议（按优先级）

1. ~~**让 GitHub Pages 真正跑起来**~~ → **已完成（2026-12-10 21:16）**：站点
   <https://aaronike.github.io/llm-study/>，仓库 `aaronike/llm-study`，两个 job 全绿，headless 实测静态模式正常。
   后续只需在数据变化时 `python3 deploy/export_static.py` + 提交，push 会自动触发重新部署。
   > 认证：Windows 侧 GCM 已缓存凭据，`git push` 可直接（WSL 侧仍需 PAT）。
   > 历史的 9 个提交作者仍是占位，若要改写需 force push（默认不做）。
2. ~~修 `eval_server.py` 的模型预设~~ → **已完成**（2026-12-10 20:40，见 §5.2-9/10）。页面下拉框现已显示
   `Qwen3.5-0.8B (:8002)` / `Nemotron-3.5-Bolt-E2B (:8003)` / `Qwen3.5-9B (:8001)`，8003 可直接选择。
3. **补评测**：配 `HF_TOKEN` 跑 GPQA Diamond（198 题，note 要求 chat+足够 max_gen_toks）；Global PIQA 用 `limit` 抽样；
   9B 恢复/换卡后按官方口径（thinking、5-shot、limit≥500）重跑 C-Eval/MMLU-Pro 做一次正式对照。
4. **9B 的取舍**：若长期需要 9B，要么换 ≥24GB 卡（可开全量图+MTP+4k ctx），要么在「小模型常驻」与「9B 独占」间做脚本化切换（已有 `stop-model/start-model`，可加一个 `scripts/switch-profile.sh`）。
5. **静态数据自动化**：在本机装 self-hosted runner，启用 `.github/workflows/snapshot.yml`（每小时导出+提交），
   让 Pages 数据自动新鲜；否则在 README 里注明"数据为某日快照"。
6. ~~仓库质量：给导出/关键路径加 smoke 校验~~ → **已完成**：`scripts/tools/check_static_site.py`
   （校验页面/快照/runtime.js 的 API_MAP+PAGE_MAP 覆盖关系；5 个注入缺陷的负向自测全部抓到），
   已接进 `pages.yml` 的 `check` job。剩余可选：补 LICENSE / 贡献说明（目前无）。
7. **收尾旧资料**：把旧 workspace 里仍被引用的素材（如更多截图、`eval_runs` 全量历史）按需迁入新仓库；
   旧目录确认无引用后可归档（不要直接删，先 `notes/` 里登记）。
8. **可选功能**：对话页历史会话、评测配置矩阵一键回归、页面上标注"静态快照时间"。
   > 已知静态站限制：run 详情/逐题样本走 `/api/runs/<id>` 与 `/samples`，这两个路径没有静态映射，
   > 静态模式下点开历史 run 只会显示"没有可展示的结果"；总览矩阵（`/api/overview`）不受影响。

---

## 7. 目录重构交接（旧 workspace → 新仓库）

### 7.1 映射关系

| 旧位置（`deepseek-harness/default-workspace/wsl-setup/`） | 新位置（`llm-study/`） |
|---|---|
| `study.html` `model.html` `models.html` `arch.html` `tuning.html` `kvcache.html` `quant.html` `eval.html`（+ 后加的 `deploy.html`） | `docs/*.html`（+ 新增 `docs/index.html`、`docs/assets/runtime.js`、`docs/data/*.json`） |
| `gateway.py` `eval_server.py` `chat_ui.py` `model_registry.json` | `server/` |
| `official_scores*.json` `benchmarks_meta.json` `batch_eval_results.json` `quant_data.json` `kvcache_data.json` | `data/` |
| `eval_runs/` | `data/eval_runs/` |
| `01-check.sh`…`28-tune-seq.sh`、`tmp-*.sh`、`probe-*.sh`、`start-all.sh` | `scripts/archive/`（64 个历史脚本） |
| `batch_all_evals.py`、`tps_sweep.py`、`quant_drift.py` 等探针/压测脚本 | `scripts/tools/`（19 个，含 CDP 页面验收/静态站预览脚本） |
| `start-all.sh` 的职责 | 拆分为 `scripts/start-services.sh` / `stop-services.sh` / `start-model.sh` / `stop-model.sh` |
| `*.png` 截图 | `assets/screenshots/`（52 张） |
| `export_static.py` | `deploy/export_static.py`（已重写为抓 live API → `docs/data/`） |
| `deploy_2models.md` | `notes/deploy_2models.md` |
| `architecture.html` | `archive/architecture.html`（早期单文件版） |
| `site/`（旧静态导出产物） | 废弃，由 `docs/` + `deploy/export_static.py` 取代 |

### 7.2 重构后必须知道的改动

- 页面**不再内联业务数据**：统一 `fetch('data/xxx.json')`（相对路径）+ `docs/assets/runtime.js` 做环境自适应；
- `gateway.py` 新增两条**只读静态路由**：`GET /data/<白名单>.json`、`GET /assets/runtime.js`（live 模式下页面也能加载）；
- 页面导航在 live 模式仍是 `/study/...` 绝对路径；静态模式由 `runtime.js` 重写为扁平相对文件 `study.html` 等；
- 服务已按新路径重启（`/mnt/c/Users/admin/Documents/llm-study/server/*.py`），旧路径进程不要同时再起（端口冲突）。
- **双模式验收已完成**（Chrome CDP 全量检查）：
  - live（经 `:8000` 网关）：8 页全部 `mode=live`，右上角徽标「● 实时」，console error 0；
  - static（`cd docs && python3 -m http.server 8099`）：8 页全部 `mode=static`，徽标「◐ 静态快照」，console error 0，
    评测矩阵 13 行 × 3 模型、study 指标、model 架构图、kvcache/quant/arch 图表均从 `docs/data/*.json` 正常渲染；
  - 静态模式下写操作按预期降级为提示（压测/发起评测/对话不可用、model 页分词流程禁用），不是 JS 报错；
  - 验收工具：`scripts/tools/cdp_client.py`、`cdp_scenarios.py`、`start_static.sh`；截图：`assets/screenshots/env-{live,static}-*.png`。

### 7.3 Git 仓库状态（本次交接产出）

```bash
cd /mnt/c/Users/admin/Documents/llm-study
git status --short        # 应为空（干净）
git log --oneline         # 至少 1 条初始提交
```

- 默认分支 `main`；`.gitignore` 排除了 `data/logs/`、`*.pid`、`__pycache__/`、`site/`、`*.tmp`、`*.bak*`、
  `data/eval_runs/**/*.log`；**`docs/data/` 必须保留**（静态站数据）。
- `.gitattributes` 统一 shell/python/html 为 LF，避免 WSL 执行 `.sh` 报 `$'\r'`。
- 提交身份：早期 7 个提交的作者是占位值 `llm-study <llm-study@local>`；**2026-12-10 21:05 起**本地 `user.name/email`
  已设为 `aaronike <aaronike@gmail.com>`（仅本仓库 `.git/config`，未改全局）。首推前可把历史作者一并改写：

```bash
bash scripts/push-to-github.sh <用户名>/<仓库名> --rewrite-author   # 重写全部提交作者后再推送
```

- 已提交 7 个 commit（`02accd7` 初始化 → `eac13a9`/`19a7c72` 静态站双模式 → `79f63c3` 评测口径修复 →
  `3386818` 自检/回归脚本 → `b2edf2`/`0c42032` Pages 前置校验）。

### 7.4 GitHub Pages 配置（未完成，需接手者执行）

1. 建远程仓库并推送：`bash scripts/push-to-github.sh <用户名>/<仓库名>`
   （脚本会检查工作区/身份/remote 并推送；也可手写 `git remote add origin <url> && git push -u origin main`）；
2. GitHub 仓库 **Settings → Pages → Build and deployment → Source = GitHub Actions**（推荐，用 `.github/workflows/pages.yml`）；
   或选 `Deploy from a branch` → `main` → `/docs`；
3. 访问 `https://<user>.github.io/<repo>/` 验收；入口 `docs/index.html`；
4. 静态数据更新：本机服务在跑时 `python3 deploy/export_static.py` → 提交 `docs/data/` 与 `docs/index.html`；
5. 可选：安装 self-hosted runner 后启用 `.github/workflows/snapshot.yml` 定时刷新（GitHub 托管 runner 访问不到本机服务）。

> 认证提示（2026-12-10 21:10 实测）：remote 已指向 `https://github.com/aaronike/llm-study.git`
> （仓库存在、public、空的、默认分支 `main`）。本机**无** `gh`、SSH 私钥、credential helper，
> 也没有任何已缓存的 GitHub 凭据 —— 直接 `git push` 会得到 `remote: No anonymous write access`。
> 两条可行路径：
> 1. **Windows 终端推（推荐，免 PAT）**：PowerShell 里 `cd C:\Users\admin\Documents\llm-study; git push -u origin main`，
>    Windows 自带 Git Credential Manager 会弹浏览器登录一次并缓存（已验证 Windows git 能干净操作本仓库）；
> 2. **WSL 终端推**：`cd /mnt/c/Users/admin/Documents/llm-study && git push -u origin main`，
>    要求输入 GitHub 用户名 + **PAT**（当密码用，需 repo 权限，不缓存）。

---

## 8. 文件与命令索引

| 需要什么 | 去哪里 |
|---|---|
| 启停服务 / 模型 | `scripts/start-services.sh`、`stop-services.sh`、`start-model.sh`、`stop-model.sh` |
| 模型注册表（端口/参数） | `server/model_registry.json` |
| 页面源码（9 页） | `docs/*.html`（**不要手改 docs/assets、docs/data**，由导出脚本生成）；`deploy.html` = 部署管理 |
| 静态站自检 | `python3 scripts/tools/check_static_site.py` |
| 静态导出 | `deploy/export_static.py` |
| 评测后端 / 历史 run | `server/eval_server.py`、`data/eval_runs/`、`http://localhost:8010/api/runs` |
| 官方分 / SOTA | `data/official_scores.json`、`data/official_scores_extra.json`、`data/benchmarks_meta.json` |
| 评测方法/结果 | `notes/EVAL_RESULTS.md` |
| 双小模型部署简报 | `notes/deploy_2models.md` |
| 历史一次性脚本 | `scripts/archive/`（只读追溯） |
| 探针/压测工具 | `scripts/tools/` |
| 发布前自检（静态站） | `python3 scripts/tools/check_static_site.py`（Pages 工作流的前置 `check` job 也跑它）；`--published` 校验发布产物 |
| 部署管理页验收 | `python3 scripts/tools/cdp_deploy_page.py`（live 模式，headless Chrome 实跑：卡片/选中/按钮态/无 console error；需 gateway+模型） |
| Pages 产物验收 | `python3 scripts/tools/cdp_static_publish.py`（剔除了 deploy 文件的站点：无部署入口/计数 6/无 console error） |
| 动态页面改进方案 | `notes/PAGE_DYNAMICS_PLAN.md` |
| 小型 SFT 任务设计 | `notes/SFT_TASK.md` |
| 官方分口径回归 | `python3 scripts/tools/test_official_mapping.py` |
| 多会话并行（worktree / 运行时租约） | `scripts/wt.sh`、`scripts/runtime-lease.sh`、`notes/PARALLEL_WORK.md` |
| 截图 | `assets/screenshots/` |
| 服务日志 / pid | `data/logs/`（不入库） |
| 模型日志 | `/models/.run/vllm-qwen08.log`、`/models/.run/vllm-nemotron.log` |

**模型/环境重建提示**：仓库不含权重与 venv。新机器需要：WSL2 发行版（可用 `wsl --import` 导入 rootfs）→
`/opt/venv` 装 vLLM 0.35.0 + lm-eval 0.4.13 + `math_verify` + `antlr4-python3-runtime==4.11` →
`/models` 放三个模型（hf-mirror 下载）→ 按第 2.4 节启动。环境搭建历史可参考 `scripts/archive/01-check.sh`、`02-install.sh`、
`03-model.sh`、`08-download-qwen35.sh` 等（注意其中路径为旧目录，需自行调整）。

---

## 9. 新会话开场提示（可直接复制给下一个 agent）

```text
接手项目：C:\Users\admin\Documents\llm-study（WSL: /mnt/c/Users/admin/Documents/llm-study）。
先读：README.md、notes/SESSION_HANDOFF.md、notes/EVAL_RESULTS.md。
当前状态：:8000 网关 / :8010 评测 / :8080 对话 在跑；vLLM :8002 Qwen3.5-0.8B、:8003 Nemotron-3.5-Bolt-E2B 在跑；
:8001 Qwen3.5-9B 因显存不足离线（恢复需先停两个小模型，用 scripts/stop-model.sh / start-model.sh）。
提交前跑一次：python3 scripts/tools/check_static_site.py（静态站自检，也会在 Pages 工作流里跑）。
禁止改动（除非明确要求）：docs/assets/*、docs/index.html（由导出脚本生成）、docs/data/*（快照，用 deploy/export_static.py 刷新）。
Git 仓库已初始化（main 分支，3 个提交）；GitHub Pages 工作流在 .github/workflows/pages.yml（含 check 前置 job），尚未配置 remote 与 Pages Source。
任务目标：<在这里写你的任务>。完成后请更新本交接文档与 README 中受影响的章节，并保持 git status 干净。
```

---

## 10. 本次交接产出的新增文件

- `README.md` —— 项目总览 / 快速开始 / GitHub Pages / 环境 / FAQ
- `notes/SESSION_HANDOFF.md` —— 本文件
- `notes/EVAL_RESULTS.md` —— 评测方法与 3 模型 × 13 测试集结果
- `.gitignore`、`.gitattributes`
- `.github/workflows/pages.yml` —— GitHub Pages 部署（含 `check` 前置 job）
- `.github/workflows/snapshot.yml` —— 可选：自托管 runner 定时快照（模板）
- `scripts/tools/check_static_site.py` —— 静态站发布前自检（页面/快照/runtime 映射覆盖）
- `scripts/tools/test_official_mapping.py` —— 官方分口径 + tokenizer 预设回归（纯函数，不占 GPU）
- `git` 初始提交（默认分支 `main`）

> 例外：`docs/assets/runtime.js`、`docs/data/*.json`、`docs/index.html`、`deploy/export_static.py`、`server/gateway.py`
> 的静态路由改动由 `frontend-env-split` 并行产出，若本文件所记时间点之后仍有更新，以仓库实际内容为准。

