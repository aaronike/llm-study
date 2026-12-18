# 知识页面改进方案：用「运行动态」讲清 LLM 的推理与调优机制

> 状态：**方案（未实施）** · 2026-12-15
> 2026-12-18：页面审查整改（见 `notes/PAGE_REVIEW_2026-12-18.md §6`）已完成采样/注意力/评测方法补节、长页 TOC、计划类内容折叠与最小 `base.css` 抽取；本方案的**动效/模拟器**部分仍未实施，排期时请与上述已改结构对齐。
> 2026-12-18（TODO 收尾）：调优附录 B 与 kvcache §7 已分别移入 `notes/TUNING_EVAL_ROADMAP.md`、`notes/KVCACHE_PANEL_PLAN.md`；三者（本方案 / 路线图 / 面板改造）可共用 `/study/api/bench` 与压测 job 数据，排期时一起做接口层；本方案仍**未实施**。
> 范围：8 个知识页（概览、多模型、谱系、架构、调优、KV Cache、量化、评测）
> 不含：部署管理页（`/study/deploy`，仅本机、需后端、不发布到 GitHub Pages）

## 0. 一句话

现在知识页是「静态图文 + 公式」，读者要自己在脑子里把时间轴跑一遍。建议给每页加
**1–2 个可交互的动效/模拟器**：把 prefill/decode、KV 分配、批处理调度、量化、投机解码这些
「运行中的机制」用**可暂停、可单步、可调参**的动画演示出来；所有数字仍锚定本机实测，
并明确区分「实测值」与「示意模型」。

## 1. 现状与缺口

| 页面 | 现在讲清了什么 | 缺的那个「动态」 |
|---|---|---|
| 概览 study.html | 9 节概念 + 表格 + 公式（prefill/decode、TTFT/ITL、KV、batch、显存账本、量化、投机、上下文） | 读者看不到「一个 token 怎么走完一遍」「并发上去后 KL 池怎么被抢光」 |
| KV Cache kvcache.html | 容量公式、块池计算、98.2% 前缀命中案例、抢占 | 块池分配/复用/驱逐是一个**过程**，现在是结果表 |
| 调优 tuning.html | 20 项优化手段、本机可用性、A/B/C 三套配置实测 | 不知道某个开关**为什么**把 TTFT 从 1608ms 降到 185ms |
| 量化 quant.html | FP8 覆盖范围、逐层漂移数据 | 没有「切换位宽 → 权重体积/耗时」的直接手感 |
| 架构 arch.html | 算子序列、kernel→指令、roofline、ITL 预算条 | roofline 上的点不会动；一次前向的回放缺失 |
| 多模型 model.html | 结构图、真实 tokenizer 示例、数据流 | tokenizer 只给结果，没有「逐 token 进入 KV」的过程 |
| 谱系 models.html | 14 个模型对比表、roofline 估算 | 谱系是静态矩阵 |
| 评测 eval.html | 3×13 矩阵、runner 口径、差值 | 差值与口径差异没有可视化（可用动效但优先级较低） |

## 2. 设计原则（必须遵守）

1. **零依赖、离线可用**：纯 `vanilla JS + SVG/Canvas`，不引 CDN/字体/库；GitHub Pages 静态模式必须能跑。
2. **动效是解释，不是装饰**：每个动效必须绑定一个**机制**和一个**可调参数**（时间、并发、位数、ctx…），
   旁边有文字版结论；关掉动画（`prefers-reduced-motion`）也能得到同样的信息。
3. **数据分层**：实测量（55 tok/s、4 并发 89、TTFT 185ms、KV 池 51,143 tokens、98.2% 命中、quant 漂移…）
   必须注明来源；**示意模型**（如 s>t 的排队仿真）必须写「示意，非实测」。
4. **一页一个主交互**：避免同一屏多个自动播放。默认自动播放仅 1 个；进入视口的动效播放一次即可，
   之后由用户控制（播放/暂停/单步/重置/速度 0.5×–4×）。
5. **性能预算**：仅 `requestAnimationFrame` 驱动；`IntersectionObserver` 离屏即停；
   每页新增脚本 ≤ 25KB（gzip 前）、新增 DOM ≤ 200 节点；离开视口后不占 CPU。
6. **可验收**：每个动效有稳定 `id`（如 `#anim-prefill-decode`），供 headless Chrome 验收脚本断言存在、
   未抛异常、在 `prefers-reduced-motion` 下仍渲染终态；`console error` 必须为 0。
7. **静态站友好**：数据从 `docs/data/*.json` 或页内常量取；不依赖后端 API；live 模式不额外退化。

## 3. 公共组件（先做，约 0.5–1 天）

新增 `docs/assets/dyn.js`（一个 IIFE，暴露 `window.LLMDyn`）：

| 模块 | 作用 |
|---|---|
| `LLMDyn.register(el, opts)` | 统一生命周期：IntersectionObserver 启停、可见时启动、不可见时暂停、`reduceMotion` 时直接调用 `renderFinal()` |
| `LLMDyn.step(player)` | 统一时轴控制条：▶/⏸、单步、重置、速度；键盘可操作（空格/←/→） |
| `LLMDyn.fmt` | 数字格式化（GB/MiB、tok/s、ms），与现有页面一致 |
| `LLMDyn.palette` | 颜色 token（读页面 CSS 变量，保证深色主题一致） |

动画量级建议：< 6 条时间轴/页；每帧计算量 < 2ms（数十个图元即可，别做粒子系统）。

## 4. 按页面方案

优先级：**P0** = 首轮必做（解释力最大、实现最直接）；**P1** = 第二轮；**P2** = 可选。
工作量按「熟悉现有页面后」估：S ≤ 0.5 天，M ≈ 1 天，L ≈ 1.5–2 天。

### 4.1 概览 study.html —— 首屏「prefill vs decode」双车道（P0 / M）

- **动效**：画布左右两条车道。
  - 左：prompt 的 N 个 token方块**同时**排开 → 一次前向全部点亮（prefill，算力受限，颜色用「算力」色）。
  - 右：从上一步产出的 1 个 token 开始，**每步点亮 1 个**，步骤间隔按带宽栏宽度（decode，带宽受限）。
  - 顶部两个计量条：`Tensor Core 算力占用` vs `显存带宽占用`，随阶段切换；右侧实时显示当前模拟的
    `TTFT / ITL / 单流 tok/s`。
- **交互**：滑块 `prompt 长度`（8–2048）、`输出长度`（1–512）；按钮「单步」逐 token 推进。
- **锚定数据**：9B FP8 单流 55 tok/s、4 并发 89 tok/s、TTFT 185ms（CUDA Graph）、10.71 GiB 权重、
  672.3 GB/s（`notes/SESSION_HANDOFF.md` §3.5、§3.3、`docs/arch.html` 硬件表）。
- **实现**：`<canvas id="anim-prefill-decode">` 或纯 CSS 网格；每步由 `requestAnimationFrame` 计时；
  公式在右下角实时重算（`decode 每步下限 = 权重字节 / 带宽`）。
- **验收**：标题旁有「示意模型 · 数字锚定本机实测」角标；reduce-motion 下静态显示两步结果。

### 4.2 概览 study.html —— 并发 / 指标取舍滑块（P1 / M）

- 并发滑块 1→4→8：三条曲线（TTFT、ITL、系统吞吐）用实测锚点（9B ctx 2048 下 KV 池 4,568 tokens，2.23× 并发；
  4 并发 89 tok/s vs 4×55=220 不可能）做分段线性/排队公式近似。
- 明确写「示意：排队模型（M/M/1 近似），不是压测」；旁边保留 A/B/C 实测表链接。

### 4.3 KV Cache kvcache.html —— 块池分配动画（P0 / M）

- **动效**：40–60 个小方格（1 块 = 16 token，示例）代表 KV 块池：
  1. 请求 A（256 token）进入 → 逐块亮起（prefill 完成时一次性占用）；
  2. 请求 B 带着相同的系统提示词 → 前缀块**高亮复用**（不新占），命中率计数器走到 98.2% 案例的 46 块 / 2,944 token；
  3. 池满 → 新请求排队 / 触发抢占（红块被回收并标「recompute」）。
- **交互**：`ctx` 滑块、`并发` 滑块、`prefix 命中率` 滑块（0–100%）、「再来一条长请求」按钮。
- **锚定数据**：`--kv-cache-memory` 三实例池容量（9B 4,568 tokens / 0.8B 20,239 / Nemotron 53,143）、
  block_size 64、`kvcache.html` §5 的 98.2%（46 块 / 2,944 token / 余 53 token）。
- **验收**：空态、正常态、抢占态三个关键帧截图可复现（由 `step` 控制）。

### 4.4 调优 tuning.html —— 配置开关面板（P0 / L）

- **动效**：一张「配置卡」：`eager / CUDA Graph(batch=1) / 全量图[1,2,4,8] / chunked prefill / prefix caching /
  FP8 KV / MTP 投机 / FP8 权重` 若干个开关与数字输入。切换时右侧实时重算并显示：
  - 显存账本（权重 + KV + 激活 + 图）；是否装得下（16,376 MiB）；
  - 用实测锚点填表：A（eager 2304 / 22.8 / 59 / 1608ms）、B（全量图 1728 / 55.4 / 142 / 758ms，
    10 次尝试 4 次失败）、C（batch=1 图 2048 / 55.0 / 89 / 185ms，KV 池 4,568 tokens）；
  - 不适用项（FP8 KV- Ada 需 FA3/FA4、MTP ~1.5GB 会 OOM）标红并给一句原因。
- **交互**：预设按钮「A 基线 / B 全量图 / C 当前采用」；也可自由拖动。
- **验收**：三个预设的结果与 `SESSION_HANDOFF.md` §3.5 表格一致（自动断言可写进 `scripts/tools/`）。
- 价值：这是「为什么 185ms 而不是 1608ms」最直观的一页。

### 4.5 调优 tuning.html —— continuous batching 甘特图（P1 / L）

- 3 条请求的时间线：prefill（按 chunk 分段）→ decode 步；列出每 step 的 running/waiting 数；
  打开 `prefix caching` 时高亮复用块；打开 `chunked prefill` 时展示长 prefill 被切分不阻塞 decode。
- 数据：示意时间轴（标「示意」），但步数/耗时锚定 4 并发 89 tok/s 等实测。

### 4.6 量化 quant.html —— 位宽切换 + 逐层热力条（P0 / M）

- **动效**：`BF16 / FP8(W8A8) / INT4` 三档切换：
  - 权重体积条（18 GB → 10.71 GiB → ≈5.4 GiB）；
  - 262 个 linear 层的热力条（哪些层被量化、哪些保持 bf16：embedding/视觉塔）；
  - 「每 token 读取时间」条（17.1 ms / 58.5 tok/s 理论上限）随档位变短；
  - 量化误差/漂移柱状图用 `data/quant_data.json`（已有逐层数据）。
- **交互**：切换档位、hover 某一层看数值；点击「为什么 INT4 本机没落地」展开说明（无官方 AWQ/GPTQ 权重）。
- **验收**：数值与 `SESSION_HANDOFF.md` §3.3/§3.5、`notes/EVAL_RESULTS.md` 一致；注意 10.71 GiB = 11.50 GB 的口径修正。

### 4.7 架构 arch.html —— 一次前向的算子流水线回放（P0 / L）

- **动效**：以现有「算子序列 → kernel → GPU 指令 → 执行单元」表为节点图：
  点「播放」后一个 token 依次经过 embedding → attention（GEMM/QK^T/softmax/PV）→ FFN → lm_head，
  当前节点高亮，右侧 roofline 上的点随 prefill/decode 位置移动（算力墙 vs 带宽墙），
  ITL 预算条逐段累加（已有静态预算条，改为动画累加）。
- **交互**：`prefill / decode` 二选一；`seed` 决定一个观感；「单步」按钮。
- **数据**：`data/arch.json`（实测对照）+ `data/model.json`（模型 breakdown）；所有数字沿用页面现有。
- **验收**：reduce-motion 下显示完整路径与最终 roofline 位置。

### 4.8 多模型 model.html —— tokenizer→KV 数据流（P1 / M）

- 在现有真实 tokenizer 示例上：点「逐步播放」→ 文本切 token（逐个高亮）→ 每 token 进入 embedding 行 →
  KV 行增加一格（与 ctx 滑块联动）；同时显示 token 数 × 每 token KV 字节。
- 复用 `data/models.json`；不新增后端请求（静态快照已经够）。

### 4.9 谱系 models.html —— 时间线 / 显存预算（P2 / S–M）

- 模型谱系按年份播放展开（点击家族高亮骨架差异卡）；或显存预算滑块（参数量→bf16/fp8/int4 体积 vs 16GB 卡）。
- 优先级较低：这一页的价值在对比表本身。

### 4.10 评测 eval.html —— 差值可视化（P2 / M）

- 官方分 vs 本地分的差值条（带置信区间/样本量标注），点模型切换；口径警示（thinking/shot/样本量）常驻。
- 静态、live 均可跑；不引入后端写操作。

## 5. 建议实施顺序

| 阶段 | 内容 | 产出 | 工作量 |
|---|---|---|---|
| 0 | `docs/assets/dyn.js`（生命周期 + 控制条 + reduce-motion） | 共享组件 | 0.5–1 天 |
| 1 | 概览双车道（4.1）+ KV 块池（4.3）+ 调优开关面板（4.4） | 3 个 P0 动效 | 2–3 天 |
| 2 | 量化位宽（4.6）+ 架构流水线（4.7） | 2 个 P0 动效 | 2–3 天 |
| 3 | 并发曲线（4.2）+ batching 甘特（4.5）+ tokenizer 数据流（4.8） | P1 | 3–4 天 |
| 4 | 谱系 / 评测（4.9、4.10） | P2 | 按需 |

每完成一页：跑 `python3 scripts/tools/check_static_site.py` + `cdp_static_publish.py`，
并把该页的 `h2`/卡片/动效在 live 与 Page 静态模式各开一次（无 console error）。

## 6. 验收清单（每个动效）

- [ ] 有 `id`，在页面中可见；首屏只自动播放 1 个
- [ ] 可暂停 / 单步 / 重置；`prefers-reduced-motion: reduce` 时显示最终态或静态图
- [ ] 离屏暂停（`IntersectionObserver`），无定时器泄漏
- [ ] 数字与仓库实测/文档一致，示意模型有「示意」标注
- [ ] 无 CDN/外部依赖；新增脚本 ≤ 25KB；静态与 live 两模式都不报 console error
- [ ] `check_static_site.py` 通过；`cdp_static_publish.py` 通过

## 7. 明确不做

- 不做真实推理的前端复算（不在页面里跑模型）；
- 不在知识页引入需要后端的写操作（启停/压测/发起评测只在部署管理或评测页）；
- 不做全站统一的大屏/关卡式动画，保持现有深色、信息密度高的风格。
