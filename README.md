# 本地 vLLM 多模型推理 · 监控 · 评测控制台

在 **Windows 11 + WSL2（Ubuntu 24.04）+ RTX 4070 Ti SUPER 16GB** 上从零搭起来的本地大模型实验平台：

- **多模型推理**：vLLM 0.35 同时托管 Qwen3.5-0.8B、Nemotron-3.5-Bolt-E2B（Qwen3.5-9B 可单独切换），统一走 OpenAI 兼容的 `/v1` 接口；另部署 **Nemotron-3.5-Decision-8B**（隔离 vLLM 0.36 nightly，在线 FP8，独占 16GB 显存，服务 `/v1/systemone`）；
- **监控 / 教学页面**：12 个零外部依赖的页面 —— 11 个知识页（概览、多模型、谱系、SystemOne 原理、架构、调优手册、KV Cache、FP8 量化漂移、KV 分离 / P-D 分离、评测、Strata 实测）
  加 1 个仅本机可用的 **部署管理**（选模型、启停、看该模型指标、压测）。部署管理需要本机后端，**排在导航最后，不发布到 GitHub Pages**；
- **评测控制台**：lm-eval 0.4.13 + 自研 native runner，13 个可跑测试集 × 3 个模型，页面发起、实时进度、历史 78 个 run；
- **可静态发布**：11 个知识页 + 静态快照可直接部署到 **GitHub Pages**（本仓库已内置工作流）。

> **在线站点**：<https://aaronike.github.io/llm-study/> —— 静态快照模式（无后端，读 `docs/data/*.json`），
> 压测/发起评测/对话等写操作不可用；**部署管理页不在静态站上**，本机实时版看 <http://localhost:8000/study/deploy>。

> 模型权重不在本仓库内（`/models`，约 47GB）；本仓库只保留代码、页面、评测数据与截图。

> **导航分组**：一级导航只有 **概览 / 模型 / 架构 / 调优 / 评测 / 部署管理（仅本机）** 六项。
> - 模型：多模型 / 谱系 / SystemOne 原理
> - 调优：调优手册 / KV Cache / 量化 / KV 分离（P-D 分离）
> - 评测：评测控制台 / Strata 实测
>
> 子页面在对应父页的顶部二级栏，以及调优页相应章节的专题子页入口（例如第 08 节的量化专题、第 13 节的 KV 分离 / P-D 专题）中进入；原有 URL 不变。

## 页面速览

| 概览（大模型推理基础） | 部署管理（仅本机：选模型 + 该模型指标） |
|---|---|
| ![概览](assets/screenshots/shot-overview.png) | ![部署管理](assets/screenshots/shot-deploy.png) |

| 评测总览矩阵 | 调优手册 |
|---|---|
| ![评测总览](assets/screenshots/final-eval-overview.png) | ![调优](assets/screenshots/shot-tuning.png) |

| 部署架构（算子级） | 多模型结构（Nemotron） |
|---|---|
| ![架构](assets/screenshots/shot-arch.png) | ![多模型](assets/screenshots/shot-model-nemotron-3_5-bolt-e2b.png) |

完整截图（57 张，含 live/static 双模式环境验收）见 [`assets/screenshots/`](assets/screenshots/)。
其中 `shot-study-mm.png` 是**重构前**的 `/study` 指标页，仅作历史对照；指标页现已并入 `/study/deploy`。

## 快速开始

### 0. 前置条件

- Windows 11 + WSL2，发行版 `Ubuntu-24.04`（本项目用 `wsl --import` 导入 rootfs 创建，见 [`notes/SESSION_HANDOFF.md`](notes/SESSION_HANDOFF.md)）；
- WSL 内 `/opt/venv`：Python 3.12 + **vLLM 0.35.0** + torch 2.14.0（cu130）+ **lm-eval 0.4.13**；
- 决策模型使用隔离环境 `/opt/venv-nemotron`：**vLLM 0.36.0rc1.dev146 nightly**（包含 `NemotronForDecision` 支持）；安装脚本见 `bench/nemotron-decision/tools/setup_vllm_nightly.sh`；
- 模型已下载到 `/models`：`Qwen3.5-9B`、`Qwen3.5-0.8B`、`Nemotron-3.5-Bolt-E2B-BF16`、`NVIDIA-Nemotron-3.5-Decision-8B-BF16`（约 17GB BF16）；
- HuggingFace 走镜像：`HF_ENDPOINT=https://hf-mirror.com`、`HF_HOME=/models/.hf`、`HF_HUB_DISABLE_XET=1`。

### 1. 启动推理实例（WSL，root）

```bash
wsl -d Ubuntu-24.04 -u root
cd /mnt/c/Users/admin/Documents/llm-study

# 当前默认组合：0.8B(:8002) + Nemotron(:8003)，两个实例共占约 15.9GB 显存
bash scripts/start-model.sh qwen3.5-0.8b
bash scripts/start-model.sh nemotron-3.5-bolt-e2b
```

`start-model.sh` 从 [`server/model_registry.json`](server/model_registry.json) 读取端口、上下文、量化等启动参数，自动探活（首次启动约 2–3 分钟，含 CUDA Graph 捕获）。

### 2. 启动控制台服务（gateway / chat / eval）

```bash
bash scripts/start-services.sh     # gateway:8000 + chat:8080 + eval:8010
```

服务日志与 pid 在 `data/logs/`。停止：

```bash
bash scripts/stop-services.sh
bash scripts/stop-model.sh qwen3.5-0.8b
bash scripts/stop-model.sh nemotron-3.5-bolt-e2b
```

### 3. 打开页面

| 地址 | 内容 |
|---|---|
| <http://localhost:8000/study> | **概览**：大模型推理基础知识（prefill/decode、TTFT/ITL、KV Cache、批处理、量化、投机解码…），不含实时指标 |
| <http://localhost:8000/study/deploy> | **部署管理**（仅本机、需后端、不发布到 Pages）：选择要部署的模型（启停走 `scripts/start-model.sh`），并查看该模型的 TTFT/ITL/吞吐/KV 曲线、指标明细与压测 |
| <http://localhost:8000/study/model> | **模型 · 多模型**：当前模型结构（按已部署模型动态渲染，可切换） |
| <http://localhost:8000/study/models> | **模型 · 谱系**：模型谱系与横向对比 |
| <http://localhost:8000/study/systemone> | **模型 · SystemOne 原理**：为什么决策模型能一次 read 直接打分、凭什么比聊天 LLM 快，以及接口/模型的区别 |
| <http://localhost:8000/study/arch> | 部署架构：算子 → kernel → 指令 → 硬件单元 |
| <http://localhost:8000/study/tuning> | **调优 · 调优手册**：20 项优化手段与本部署状态 |
| <http://localhost:8000/study/kvcache> | **调优 · KV Cache**：诊断与容量账本 |
| <http://localhost:8000/study/quant> | **调优 · 量化**：FP8 量化覆盖与逐层漂移 |
| <http://localhost:8000/study/pd> | **调优 · KV 分离 / P-D**：P/D 分离拓扑、请求时序、KV 交接、池化与故障模型（带图例） |
| <http://localhost:8000/study/strata> | **评测 · Strata 实测**：Qwen4 同机对比 llama.cpp、1M / kv-resident 复现与“为什么快”的机制拆解 |
| <http://localhost:8000/study/eval> | **评测 · 评测控制台**：总览矩阵、测试集说明、逐模型细节；顶部含 Elephant-1 9B（Base Labs / Baseten，Tusk INT8）、Nemotron-3.5-Decision-8B 与开源聊天模型（Qwen / DeepSeek thinking off·on）的 5 个 decision 测试集对照 |
| <http://localhost:8080> | 对话页（经网关转发到 vLLM） |
| <http://localhost:8000/v1> | OpenAI 兼容 API（`/v1/models`、`/v1/chat/completions`、`/v1/completions`、`/metrics`） |
| <http://localhost:8010/api/health> | 评测后端 API（`/api/tasks`、`/api/overview`、`/api/runs` …，也可经 `:8000/api/*` 访问） |

`/v1` 请求按 JSON 里的 `"model"` 字段路由到对应实例；未知模型名回落到第一个健康实例。例如：

```bash
curl -s http://localhost:8000/v1/models
curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"你好"}],"max_tokens":32}'
```

### 4. 切换到 9B（显存独占）

16GB 卡一次只能放 9B **或** 两个小模型。恢复 9B 前必须先停掉两个小实例：

```bash
bash scripts/stop-model.sh qwen3.5-0.8b
bash scripts/stop-model.sh nemotron-3.5-bolt-e2b
bash scripts/start-model.sh qwen3.5-9b     # FP8 在线量化，ctx 2048，单流约 55 tok/s
```

### 5. Nemotron-3.5-Decision-8B（独占显存）

决策模型与对话模型不同：它由 `state` + 若干 typed `questions` 组成请求，返回每个选项的概率与置信度，**不走 `/v1/chat/completions`**，而是 `POST /v1/systemone`。显存占用约 15GB，启动前先停掉其它模型实例。

```bash
# 先停掉 0.8B / Nemotron E2B / 9B 等其它实例
bash scripts/start-model.sh nemotron-3.5-decision-8b

# 通过网关闭名访问（默认走当前唯一健康的实例，也可显式指定模型名）
curl -s http://localhost:8000/v1/models
curl -s http://localhost:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "nemotron-3.5-decision-8b",
  "state": {"ticket": "The service is down."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
             "criteria": {"billing": "Payments and invoices", "operations": "Service outages"}}
  }
}'
```

固定部署参数：`ctx=12288`、`gpu_util=0.80`、`max-num-batched-tokens=12288`、在线 `fp8_per_tensor`。模型卡要求 BF16 约 17GB 加推理开销，BF16 放不进 16GB 卡；NVFP4 官方版本的原生 FP4 执行需要 Blackwell，本机 Ada 也不适用，因此采用 BF16 权重加载时的在线 FP8 量化。默认是 `state_sees_own_question`（精度布局）；单请求可用 `"read_kwargs":{"decision_attention_layout":"state_sees_no_questions"}` 切到 packed read（吞吐布局）。受 16GB 显存限制，实际上下文为 **12K**（模型原生 128K）。

启动后网关 `/v1/models`、`/study/api/models` 和部署管理页会自动包含 `nemotron-3.5-decision-8b`（注册表热加载，无需重启网关）。决策模型的测评脚本、原始结果和对比见 [`bench/nemotron-decision/REPORT.md`](bench/nemotron-decision/REPORT.md)。

决策模型接口与普通 LLM 的核心区别、为什么快（一次 read 直接给选项打分，不生成答案文本）见 [模型 · 决策接口原理](http://localhost:8000/study/systemone)。评测页顶部另设决策模型对照区，汇总本机 **Nemotron-3.5-Decision-8B**、**Elephant-1 9B**（Base Labs / Baseten，Tusk 0.3.2 INT8）与 Strata+Qwen、OpenCode Go DeepSeek（thinking off / thinking on）的 5 个 decision 测试集结果及 JEV / 官方公开参考；Elephant-1 的候选筛选、16GB 部署与五集结果见 [`bench/elephant-1/EVAL_REPORT.md`](bench/elephant-1/EVAL_REPORT.md)，Qwen 基线的适配方法、全量数字、耗时与限制见 [`bench/qwen4-strata/EVAL_REPORT.md`](bench/qwen4-strata/EVAL_REPORT.md)，DeepSeek/OpenCode Go 与 token 预算见 [`bench/opencode-go/EVAL_REPORT.md`](bench/opencode-go/EVAL_REPORT.md)，thinking on 全文对照见 [`bench/opencode-go/THINKING_EVAL_REPORT.md`](bench/opencode-go/THINKING_EVAL_REPORT.md)。

全量 5 集实测 token（API usage，含各自重试；pilot / 中止重跑不计）：**Qwen4 基线 30,686,453**，**DeepSeek V4.1 Flash thinking off 28,157,152**，**thinking on 32,734,730**（32,018 次 API 调用；其中 205 个问题因上游过滤/截断回退）；三者都低于 3 亿 token。thinking-on 的 EvalSafe 含 provider `content_filter` 回退，详见 [thinking-on 报告](bench/opencode-go/THINKING_EVAL_REPORT.md)。

## 目录结构

```text
llm-study/
├── README.md                     # 本文件
├── docs/                         # 静态页面 + 静态数据（Pages 发布时再剔除 deploy.html）
│   ├── index.html                # 入口（study 页副本，由 deploy/export_static.py 生成）
│   ├── study.html                # 概览：大模型推理基础知识（纯静态，无实时指标）
│   ├── deploy.html               # 部署管理：选模型 / 启停 / 该模型指标 + 压测（仅本机，不上 Pages）
│   ├── model.html  models.html  systemone.html  arch.html
│   ├── tuning.html kvcache.html quant.html pd.html strata.html eval.html
│   ├── assets/runtime.js         # 静态模式：拦截 API → docs/data/*.json、重写导航、移除 data-live-only
│   └── data/*.json               # 静态快照（metrics/models/overview/runs/benchmarks/...）
├── server/                       # 控制台后端（纯标准库，无第三方 Web 框架）
│   ├── gateway.py                # :8000 网关：页面托管 + /v1 多模型路由 + /study/api/*
│   ├── eval_server.py            # :8010 评测后端：lm-eval / native runner、run 管理、历史
│   ├── chat_ui.py                # :8080 极简对话页（经网关转发）
│   └── model_registry.json       # 模型注册表：名称/端口/路径/启动参数
├── data/                         # 评测与可视化数据（JSON 入库，日志不入库）
│   ├── official_scores.json      # Qwen3.5-9B 官方 26 项分数（model card 解析）
│   ├── official_scores_extra.json# 0.8B 官方分 + Nemotron 无官方分说明
│   ├── benchmarks_meta.json      # 6 模型官方对比表 / SOTA / 测试集说明
│   ├── batch_eval_results.json   # 批量评测汇总（含失败项）
│   ├── quant_data.json           # 量化逐层漂移分析数据
│   ├── kvcache_data.json         # KV Cache 实验数据
│   └── eval_runs/                # 78 个评测 run（* <run_id>.json + .log + 结果子目录）
├── scripts/
│   ├── start-services.sh stop-services.sh   # gateway/chat/eval 三件套
│   ├── start-model.sh  stop-model.sh        # 按注册表启停 vLLM 实例
│   ├── wt.sh                     # 多会话：worktree 生命周期（add/list/rm）
│   ├── runtime-lease.sh          # 多会话：运行时租约（GPU/端口/有状态目录互斥）
│   ├── archive/                  # 64 个历史一次性脚本（部署/调优/探针，仅供追溯）
│   └── tools/                    # 探针/压测/验收脚本：cdp_deploy_page.py（部署页 live 验收）、cdp_static_publish.py（Pages 产物验收）、check_static_site.py（静态站自检）、test_official_mapping.py（口径回归）
├── deploy/
│   └── export_static.py          # 静态导出：抓 live API → docs/data/*.json + docs/index.html
├── assets/screenshots/           # 52 张页面/评测截图
├── notes/
│   ├── SESSION_HANDOFF.md        # ★ 会话交接：时间线、当前状态、决策与踩坑、后续建议
│   ├── PARALLEL_WORK.md          # ★ 多会话并行：所有权模型、worktree 与租约用法
│   ├── EVAL_RESULTS.md           # 评测方法与结果（runner、样本量、口径、结果表）
│   └── deploy_2models.md         # 双小模型部署与评测简报（2026-12-10）
├── archive/architecture.html     # 早期单文件架构页（历史版本，保留追溯）
└── .github/workflows/            # GitHub Pages 部署 + 可选的自托管数据快照
```

## 多会话并行开发

同一个目录开多个会话时，**worktree 只隔离文件**；GPU、固定端口、`data/eval_runs/`、`docs/data/` 仍是全局唯一。
推荐模型：**1 个「运行时 owner」+ N 个「只改代码的 worktree」**。

```bash
bash scripts/runtime-lease.sh acquire --label "我在跑评测"   # 抢运行时（起服务/起模型/跑评测/刷快照/推送前）
bash scripts/wt.sh add eval-ui                              # 另开一个只改代码的会话 → ../wt-eval-ui
bash scripts/wt.sh list                                     # 谁在用运行时 / 哪些 worktree 是脏的 / 领先远端几个提交
bash scripts/runtime-lease.sh release                       # 收工释放
```

完整规则（所有权表、会话卡模板、资源清单、踩坑）见 **[notes/PARALLEL_WORK.md](notes/PARALLEL_WORK.md)**。

## 评测

- 入口：页面 <http://localhost:8000/study/eval>；后端 `:8010`；历史 run 落盘在 `data/eval_runs/`。
- 方法、runner 差异、样本量与完整结果表见 **[notes/EVAL_RESULTS.md](notes/EVAL_RESULTS.md)**。
- 官方分口径回归（纯函数，不占 GPU、不产生 run）：`python3 scripts/tools/test_official_mapping.py`
- 命令行发起一个 run（评测后端同一时刻只允许 1 个 run，并发提交返回 409）：

```bash
curl -s -X POST http://localhost:8010/api/runs -H 'Content-Type: application/json' -d '{
  "task": ["ceval-valid"], "limit": 100, "thinking": false,
  "runner": "native", "model_base": "http://127.0.0.1:8002/v1"
}'
curl -s http://localhost:8010/api/runs/<run_id>          # 进度 / 结果
curl -s 'http://localhost:8010/api/runs/<run_id>/log?tail=50'
```

## GitHub Pages 静态部署

`docs/` 就是发布目录：页面在浏览器里自动判断「有后端 → 实时模式，无后端 → 静态模式」，
静态模式读取提交到仓库的 `docs/data/*.json`，写操作（压测/发起评测/对话）会提示不可用。

1. 推送仓库（默认分支 `main`）：

   ```bash
   # 先在 GitHub 上建一个**空仓库**（不要勾 README / .gitignore / license）
   bash scripts/push-to-github.sh <用户名>/<仓库名>            # 例：aaronike/llm-study
   bash scripts/push-to-github.sh <用户名>/<仓库名> --dry-run  # 只看会执行什么
   ```
   脚本会检查工作区干净、git 身份不是占位值、配置 `origin`、推送 `main`，并打印下面的 Pages 设置步骤。
   需要把历史提交作者改成自己的，加 `--rewrite-author`（**只建议在首推前**做）。
   也可以手写等价命令：`git remote add origin https://github.com/<用户名>/<仓库名>.git && git push -u origin main`。

   **认证二选一**（本机无 `gh`、无 SSH key、无 credential helper）：

   | 方式 | 命令 | 说明 |
   |---|---|---|
   | **Windows 终端（推荐）** | PowerShell 里 `cd C:\Users\admin\Documents\llm-study; git push -u origin main` | 用 Windows 自带的 Git Credential Manager 弹浏览器登录一次并缓存，**不需要 PAT** |
   | WSL 终端 | `git push -u origin main` | 会要求输入 GitHub 用户名 + **PAT**（当密码用，需 repo 权限），不缓存 |

2. 打开仓库 **Settings → Pages → Build and deployment**：
   - **Source 选 `GitHub Actions`（推荐）**：`.github/workflows/pages.yml` 会在 push 到 `main` 或手动
     `workflow_dispatch` 时，先跑 `check` job（`scripts/tools/check_static_site.py`），
     再在 `deploy` job 里把 `docs/` 拷到 `_site/`、**剔除 `deploy.html` 与 `data/deploy.json`**（部署管理需要本机后端，不上 Pages），
     用 `check_static_site.py --docs _site --published` 复核后上传 `_site/`；
   - 也可以选 `Deploy from a branch` → 分支 `main` → 目录 `/docs`（**不推荐**：这条路径不会剔除部署管理页）。
3. 站点地址形如 **`https://<用户名>.github.io/<仓库名>/`**（入口是 `docs/index.html`）。
   项目站点是子路径，**页面里所有资源/数据引用必须用相对路径**（如 `assets/runtime.js`、`data/overview.json`）；
   导航链接由 `docs/assets/runtime.js` 在静态模式下重写为扁平的 `study.html` 等相对链接，不要手工改回绝对 `/study/...`。
   依赖后端的元素用 `data-live-only` 标记：静态模式会整体移除（部署管理导航项、入口卡片、正文链接、页脚提示），
   并把概览页的入口计数从 7 改为 6。
4. 发布前本地自检（CI 里同一份脚本，失败即阻止部署）：

   ```bash
   python3 scripts/tools/check_static_site.py                    # 全量 docs（含 deploy.html）
   python3 scripts/tools/check_static_site.py --docs _site --published   # 发布产物（须剔除 deploy 文件）
   python3 scripts/tools/cdp_static_publish.py                    # headless Chrome 实测发布产物
   python3 scripts/tools/cdp_deploy_page.py                       # headless Chrome 测本机部署页（需 gateway+模型）
   ```

   它校验：页面齐全、`docs/data/*.json` 全部可解析且有内容、`runtime.js` 的 `API_MAP`/`PAGE_MAP`
   指向的文件都存在、页面里每个绝对导航/绝对 fetch 都能被接住、`/study/deploy` 链接都带 `data-live-only`、
   资源类绝对路径为零；`--published` 还要求 `deploy.html` / `data/deploy.json` 不存在。
5. 更新静态数据：在本机服务运行时执行导出，然后提交 `docs/data/` 与 `docs/index.html`：

   ```bash
   cd /mnt/c/Users/admin/Documents/llm-study
   python3 deploy/export_static.py      # 需要 :8000 与 :8010 在跑；无服务时保留旧数据并 skip
   python3 scripts/tools/check_static_site.py
   git add docs && git commit -m "chore: refresh static snapshots" && git push
   ```

6. 可选：`.github/workflows/snapshot.yml` 演示用**自托管 runner** 定时抓取实时数据。
   GitHub 托管的 runner 访问不到本机 `127.0.0.1` 服务，必须把 runner 装在这台模型机上，
   并在仓库 Settings → Actions → Runners 中注册后该工作流才会真正执行。

## 环境要求

| 项目 | 本机实测值 |
|---|---|
| OS | Windows 11 26200 + WSL2（kernel 5.15.167.4）+ Ubuntu 24.04（`wsl --import`） |
| GPU | NVIDIA RTX 4070 Ti SUPER 16GB（Ada sm_89），驱动 621.47 / CUDA UMD 13.5 |
| CPU / 内存 | i7-14700KF（20C/28T）/ 64GB |
| 推理栈 | vLLM 0.35.0、torch 2.14.0+cu130、Python 3.12（`/opt/venv`）；决策模型另用隔离的 `/opt/venv-nemotron`（vLLM 0.36 nightly） |
| 评测栈 | lm-eval 0.4.13、math_verify、antlr4-python3-runtime==4.11 |
| 模型 | `/models/Qwen3.5-9B`（18GB bf16）、`/models/Qwen3.5-0.8B`（1.7GB）、`/models/Nemotron-3.5-Bolt-E2B-BF16`（9.7GB）、`/models/NVIDIA-Nemotron-3.5-Decision-8B-BF16`（17GB bf16，在线 FP8 部署） |
| 磁盘 | `/models` 1007GB（评测期占用 47GB）；本仓库约 17MB（含截图和评测数据，不含模型权重） |

## 常见问题

**Q1. HuggingFace 连不上 / 下载 429？**
设置 `HF_ENDPOINT=https://hf-mirror.com`、`HF_HUB_DISABLE_XET=1` 再下载；镜像有速率限制
（API 约 1 万次/5 分钟），首次拉数据集会 20–60s 重试，`hf download` 自带 retry，不要并发狂刷。

**Q2. 9B 启动失败（`No available memory for the cache blocks` / `To serve at least one request...`）？**
16GB 放不下 bf16 的 9B，必须 FP8 在线量化 + 小上下文：启动参数已固化在
`server/model_registry.json`（`quantization=fp8_per_tensor`、`ctx=2048`、`kv_cache_memory=1200000000`、
CUDA Graph 仅捕获 batch=1）。先用 `stop-model.sh` 停掉两个小模型，并确认没有游戏/桌面程序占用 GPU。

**Q3. 显存莫名不够 / 吞吐突然很低？**
WDDM 是抢占式调度，桌面程序（游戏、浏览器 GPU 加速）会抢占显存与算力。用 `nvidia-smi` 确认；
曾有游戏占用 93% 导致 135M 模型只有 38 tok/s，关掉后恢复 2400+ tok/s。

**Q4. 端口被占用 / 服务起不来？**
端口：`:8000` 网关、`:8080` 对话、`:8010` 评测、`:8001/:8002/:8003` 对话/多模态推理实例、`:8004` 决策模型推理实例。
先 `bash scripts/stop-services.sh`、`bash scripts/stop-model.sh <name>`，
再用 `ss -ltnp` 或 `data/logs/*.pid` 排查残留进程；启动日志在 `data/logs/`。

**Q5. 打开页面显示「xxx.html 尚未生成」（503）？**
`docs/` 缺页或网关启动时页面未就绪；确认页面 HTML 文件齐全。GitHub Pages 上出现白屏/数据为空，
通常是静态数据未提交（`docs/data/*.json` 不应被 .gitignore 排除）或引用了绝对路径 `/assets/...`。

**Q6. 评测里 loglikelihood 类任务（HellaSwag/ARC/Winogrande/TruthfulQA/INCLUDE）报 400？**
这类任务必须关闭 chat template：请求参数用 `"apply_chat_template": false` + `"runner": "lm_eval_completions"`。

**Q7. Nemotron 跑 loglik 报「无法推断 tokenizer」？**
它的 served name 无法映射回 HF 仓库，需显式传本地路径：
`"tokenizer": "/models/Nemotron-3.5-Bolt-E2B-BF16"`。

**Q8. GPQA 为什么一直失败？**
数据集 `Idavidrein/gpqa` 是 **gated**，无 HF token 会在 1–2 秒内失败；需要登录同意条款并配置 `HF_TOKEN`。

**Q9. 同时提交两个评测 run 返回 409？**
`eval_server` 同一时刻只允许一个 run，等前一个结束或先取消。

## 相关文档

- **[notes/SESSION_HANDOFF.md](notes/SESSION_HANDOFF.md)**：★ 新会话/新目录接手必读——完整时间线、当前部署状态、
  关键决策与 12 个踩坑、评测矩阵、未完成项、下一步建议。
- **[notes/EVAL_RESULTS.md](notes/EVAL_RESULTS.md)**：评测方法（3 种 runner）、官方分来源、样本量、3 模型 × 13 测试集结果表。
- **[bench/nemotron-decision/REPORT.md](bench/nemotron-decision/REPORT.md)**：Nemotron-3.5-Decision-8B 本机部署、Decision 测评（JevBench / When2Call / EvalSafe O*NET / BANKING77 / CLINC150）与 JEV/官方的对比、复现实验命令。
- **[bench/elephant-1/EVAL_REPORT.md](bench/elephant-1/EVAL_REPORT.md)**：Elephant-1 9B（Base Labs / Baseten）经 Tusk 0.3.2 INT8 在本机 16GB 部署并完成同一组五集；候选筛选、显存与许可、和 Jev 1.14 的公开对照及限制。
- **[bench/qwen4-strata/EVAL_REPORT.md](bench/qwen4-strata/EVAL_REPORT.md)**：同一组 5 个 decision 测试集上的 Strata+Qwen 对照基线；`/v1/systemone` 适配器、one-hot 口径、全量结果、耗时与限制。
- **[bench/opencode-go/EVAL_REPORT.md](bench/opencode-go/EVAL_REPORT.md)**：同一组 5 个 decision 测试集上的 OpenCode Go DeepSeek V4.1 Flash 对照；OpenCode Go 接口、适配器、token 消耗/预算、全量结果与限制。
- **[bench/opencode-go/THINKING_EVAL_REPORT.md](bench/opencode-go/THINKING_EVAL_REPORT.md)**：DeepSeek V4.1 Flash **thinking on** 五集全量；token 32.7M、与 thinking-off/其它基线对照、上游 content_filter 回退与敏感性分析。
- **[notes/deploy_2models.md](notes/deploy_2models.md)**：0.8B + Nemotron 双实例部署与首轮评测简报。
- **[notes/PAGE_DYNAMICS_PLAN.md](notes/PAGE_DYNAMICS_PLAN.md)**：知识页面动态化改进方案（每页 1–2 个可交互动效，讲清推理与调优机制；未实施）。
- **[notes/SFT_TASK.md](notes/SFT_TASK.md)**：小型 SFT 任务设计（SmolLM2-135M-Instruct · vLLM 控制台 FAQ 格式化问答；未实施）。
- **[notes/PARALLEL_WORK.md](notes/PARALLEL_WORK.md)**：多会话并行开发（worktree / 运行时租约）。
