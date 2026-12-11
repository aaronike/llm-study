# 多会话并行开发：所有权模型与工具

> 适用：在同一个仓库（`C:\Users\admin\Documents\llm-study`）上同时开多个会话/agent。
> 工具：`scripts/wt.sh`、`scripts/runtime-lease.sh`、`scripts/tools/check_static_site.py`
> 最后更新：2026-12-11

## TL;DR

**1 个「运行时 owner」+ N 个「只改代码的 worktree」，不是 N 个平级会话。**

```bash
# 真要做运行时的事（起服务/起模型/跑评测/刷快照/推送）：先抢租约
bash scripts/runtime-lease.sh acquire --label "我在跑 C-Eval"

# 只改页面或后端代码：开一个自己的 worktree
bash scripts/wt.sh add eval-ui            # → ../wt-eval-ui，分支 feat/eval-ui
cd ../wt-eval-ui

# 看当前谁在占运行时、有没有未提交/未推送
bash scripts/wt.sh list
```

## 为什么需要这套东西

worktree 只隔离**文件**。这个仓库还有三样资源是全局唯一的：

| 资源 | 事实 | 两个会话同时动的后果 |
|---|---|---|
| 显存 | 16GB；`:8002` + `:8003` 已占 ~15.9GiB | 第二个模型启动直接 OOM |
| 端口 | `:8000` 网关、`:8010` 评测、`:8080` 对话、`:8001-8003` 模型，都在脚本里写死 | `Address already in use`，或悄悄连到别人的实例 |
| 有状态目录 | `data/eval_runs/`、`docs/data/`、`data/logs/` | 评测被顶掉、快照被覆盖、两边各写一份难以合并 |

真实发生过的（2026-12-10 ~ 12-11）：

- 一个会话读到 `server/gateway.py` 时，另一个正在写它（2 分钟内从 69135 → 70062 字节），读到的是半成品；
- `git add -A` 差点把别人未跟踪的 `docs/deploy.html` 提交进自己的 commit；
- 对方连续提交 6 个 commit 到 `main`，其中一次就发生在脚手架自测的十几分钟内；
- 两人同时 `git push` 时，后者会被拒（non-fast-forward），而本机 GitHub DNS 时不时被污染，`pull --rebase` 会很难受。

## 所有权模型

| 层 | 谁 | 可以 | 不可以 |
|---|---|---|---|
| **L0 运行时 owner** | 同一时刻只有 1 个（通常是 primary 目录） | `start-services.sh`、`start-model.sh`、跑评测、`export_static.py`、`git push` | — |
| **L1 代码 worktree** | 任意多个 | 改 `docs/*.html`、`server/*.py`、`scripts/`、`notes/`，跑自检、静态预览 | 起服务/起模型、跑评测、刷新 `docs/data`、push |
| **L2 合并** | 回 L0 | 合并分支 → 跑自检 → 刷新快照 → 单点推送 | 并行 push |

一句话：**只有 L0 会写 `data/eval_runs/`、`docs/data/`、`data/logs/`。**

## 会话卡（开新会话时贴这段）

```text
角色：<L0 runtime owner | L1 代码会话>
worktree：<绝对路径>
分支：<feat/xxx>
租约：<已持有 | 未持有（不碰运行时）>
本次要改的文件：<列表，例如 docs/eval.html, server/eval_server.py>
不碰：data/eval_runs/、docs/data/、server/gateway.py（他人正在改）
收工条件：<自检通过 + 分支可合并 | 已 release 租约>
```

## 工具

### `scripts/wt.sh` —— worktree 生命周期

```bash
bash scripts/wt.sh add <名称> [--branch <分支>] [--from <ref>]   # 默认分支 feat/<名称>，目录 ../wt-<名称>
bash scripts/wt.sh list                                          # 所有 worktree + 脏净 + 租约持有者 + 端口 + 领先/落后
bash scripts/wt.sh rm  <名称> [--force] [--delete-branch]
bash scripts/wt.sh path <名称>                                   # 只打印路径，便于 cd
```

设计取舍：

- worktree 放在仓库**同级**目录（`../wt-<名称>`），不放进仓库内部——否则会被页面/导出脚本/自检当成项目文件扫到；
- 删除走 `git worktree remove` + `worktree prune`，不用 `rm -rf`（否则 `.git/worktrees/` 留死元数据）；
- `rm` 默认拒绝删除有未提交改动的 worktree（要删得显式 `--force`）。

### `scripts/runtime-lease.sh` —— 运行时租约

```bash
bash scripts/runtime-lease.sh acquire [--label 说明] [--ttl 秒] [--allow-busy] [--force]
bash scripts/runtime-lease.sh renew      # 续期
bash scripts/runtime-lease.sh release    # 释放（收工必做）
bash scripts/runtime-lease.sh status     # 谁持有 / 端口占用 / 我是什么角色
bash scripts/runtime-lease.sh guard      # 我是 owner 才 exit 0，适合放在脚本开头
```

关键设计：

- 租约文件在 **`git-common-dir`（即主仓库 `.git/runtime-lease`）**，所以所有 worktree 共享同一份。
  放 `data/runtime.lock` 是错的——那只会出现在各自的 worktree 里，等于没有互斥。
- 不进版本库、`git status` 看不到。
- **用 TTL 判过期而不是 PID**：`acquire` 是短命进程，用 PID 判活会立刻变成"陈旧租约"。默认 TTL 12 小时，过期后他人可接管。
- `acquire` 时探测 6 个端口，被占则拒绝（`--allow-busy` 可越过，用于"这些服务是我自己刚起的"）。
- 想强制把 owner 判定接进启停脚本，可在 `scripts/start-services.sh` 开头加一行（默认不加，避免影响现有用法）：
  `bash "$(dirname "$0")/runtime-lease.sh" guard || exit 1`

### `scripts/tools/check_static_site.py` —— 静态站门禁

改完页面必跑；GitHub Pages 工作流的 `check` job 跑的就是它。

```bash
python3 scripts/tools/check_static_site.py    # 退出码 0 才可发布
```

## 典型工作流

### 1) 开一个只改页面的会话

```bash
cd /mnt/c/Users/admin/Documents/llm-study
bash scripts/wt.sh add eval-ui
cd ../wt-eval-ui
# 改 docs/eval.html ...
cd docs && python3 -m http.server 8123     # 静态模式预览，不用 GPU、不抢端口
python3 scripts/tools/check_static_site.py # 提交前自检
git add docs/eval.html && git commit -m "feat(eval): ..."
```

> **注意**：新 worktree 里只有**已提交**的内容。刚写好但还没 commit 的脚本/页面不会出现在新 worktree 里，
> 此时要按绝对路径调用（`bash /mnt/c/.../llm-study/scripts/wt.sh list`），或者先 commit。

### 2) 合并回主分支

```bash
cd /mnt/c/Users/admin/Documents/llm-study
git merge --no-ff feat/eval-ui
python3 scripts/tools/check_static_site.py
python3 scripts/tools/test_official_mapping.py
bash scripts/wt.sh rm eval-ui --delete-branch
```

### 3) 需要跑评测/起服务

```bash
bash scripts/runtime-lease.sh acquire --label "重跑 C-Eval 100 题"
bash scripts/start-services.sh
bash scripts/start-model.sh qwen3.5-0.8b
# ... 评测 / 导出快照 / 推送 ...
git push origin main
bash scripts/stop-model.sh qwen3.5-0.8b
bash scripts/stop-services.sh
bash scripts/runtime-lease.sh release
```

## 资源清单（改动前先确认）

| 项 | 位置 / 端口 | 是否允许并发 |
|---|---|---|
| 网关 / 评测 / 对话 | `:8000` / `:8010` / `:8080` | ❌ 单实例 |
| 模型实例 | `:8001` 9B（离线）、`:8002` 0.8B、`:8003` Nemotron | ❌ 16GB 一次一组 |
| 评测历史 | `data/eval_runs/` | ❌ 单写者 |
| 静态快照 | `docs/data/` | ❌ 只由 `deploy/export_static.py` 生成 |
| 服务日志 | `data/logs/` | ❌ 单写者 |
| 页面 / 后端代码 | `docs/*.html`、`server/*.py`、`scripts/` | ✅ 用 worktree 分 |
| 文档 | `notes/`、`README.md` | ✅ 但注意同文件冲突 |

## 踩坑清单

1. **新 worktree ≠ 完整工作区**：只有已提交内容；未跟踪的新文件不会出现。
2. **`scripts/tools/start_static.sh` 里 `docs` 路径写死成主仓库**：在 worktree 里别用它，直接 `cd docs && python3 -m http.server <端口>`。
3. **一个 worktree 只用一种工具链**（全 WSL 或全 Windows）。仓库已设 `core.autocrlf=false`、`core.filemode=false`、`.gitattributes` 统一 `eol=lf`，但混用仍会让 index 的 stat 抖动。
4. **`.git` 是共享的**：分支、remote、stash 都是全局的，别在两个 worktree 里同时切同一分支。
5. **drvfs 上 mode 位不保留**（所有 `.sh` 都是 644），调用一律用 `bash scripts/xxx.sh`，别指望 `./xxx.sh`。
6. **GitHub 推送可能因 DNS 污染失败**（`github.com` 被解析到 `57.155.x.x`）：表现为 `Connection was reset`，重试即可；`api.github.com` 通常是通的。

## 不用 worktree 时，至少守这三条

1. 永远 `git add <显式路径>`，**永不** `git add -A`；
2. 开工前 `git status` 必须干净，不干净先问清楚是谁的改动；
3. 只有 L0（租约持有者）能 `git push`。

## 并发度建议

| 场景 | 建议 |
|---|---|
| 1 个人、1 台机、16GB 卡 | **默认串行**。并行只在"改不同页面/不同模块"时才有收益 |
| 要并行 2-3 个前端/文档会话 | 用 worktree，全部标 L1，不碰运行时 |
| 要同时跑评测 + 改代码 | 评测会话持租约（L0），改代码会话走 worktree（L1）——这是唯一推荐的并行组合 |
| 只做调研/审计 | 不用 worktree，用只读 subagent |
