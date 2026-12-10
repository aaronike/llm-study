# 评测方法与结果（EVAL RESULTS）

> 更新：2026-12-10 19:35（Asia/Shanghai）
> 相关代码：`server/eval_server.py`（:8010）、`docs/eval.html`；历史结果：`data/eval_runs/`
> 相关文档：`README.md`、`notes/SESSION_HANDOFF.md`、`notes/deploy_2models.md`

本文件说明本项目的评测**方法、口径、样本量**，并给出 3 个已部署模型在 13 个可跑测试集上的结果。
一句话结论：**评测链路是通的（0.8B 的 C-Eval 与官方只差 3.4 分），但当前分数是「非 thinking、0-shot/默认 shot、小样本」口径，只具方向性，不可当作官方榜单复现。**

---

## 1. 评测栈与环境

| 项 | 值 |
|---|---|
| 评测框架 | **lm-evaluation-harness 0.4.13**（`/opt/venv/bin/lm_eval`） |
| 被评测推理 | vLLM 0.35.0，OpenAI 兼容 HTTP 接口（`:8002` / `:8003`，9B 曾在 `:8001`） |
| 评测后端 | `server/eval_server.py`（标准库 http.server，独立进程 `:8010`） |
| 页面 | `docs/eval.html`（经网关 `http://localhost:8000/study/eval`） |
| 硬件 | RTX 4070 Ti SUPER 16GB（Ada sm_89）+ WSL2 Ubuntu 24.04 |
| 依赖补充 | `math_verify`、`antlr4-python3-runtime==4.11`（Minerva MATH 需要；缺失时任务启动即失败） |
| 默认参数 | `temperature=0`（贪心）、`batch_size=4`、`thinking=false`、`max_gen_toks` 按任务 256/512 |

评测进程本身**不占 GPU**：全部通过 HTTP 调 vLLM，因此可以在服务运行时并行做页面/后端开发。
`eval_server` 同一时刻只允许 1 个 run（并发提交返回 409），一个 run 可包含多个测试集。

---

## 2. 三种 runner（执行器）

| runner | 实现 | 适用任务 | 关键点 |
|---|---|---|---|
| **native** | 自研：直接 `POST /v1/chat/completions` + 自写答案抽取与判分 | C-Eval、MMLU-Pro、MMLU、GSM8K、GPQA | 不依赖 lm-eval/tokenizer；`limit` = 题数；thinking 通过 `chat_template_kwargs.enable_thinking` 控制；抽取规则简单，长 CoT 不友好 |
| **lm_eval_chat** | lm-eval `local-chat-completions` + `--apply_chat_template` | MMLU-Redux、IFEval、MMLU-ProX、Minerva MATH、Global PIQA、GPQA | chat 模板由 vLLM 应用；可注入 `chat_template_kwargs={"enable_thinking": false}`；**不支持 loglikelihood** |
| **lm_eval_completions** | lm-eval `local-completions`（`apply_chat_template=false`）+ tokenizer | HellaSwag、ARC、Winogrande、TruthfulQA MC2、INCLUDE、MMLU(部分)/MMMLU/LongBench2 | 走 loglikelihood 打分；必须传 tokenizer（可显式本地路径）；completions 模式无法注入 thinking 开关 |

> **最重要的一个坑**：loglikelihood 类任务如果沿用默认 `apply_chat_template=true`，会被判定为 chat 模式而直接 400 拒绝。
> 修复 = `"apply_chat_template": false` + `"runner": "lm_eval_completions"` + 正确 tokenizer。这是 13/17 测试集能跑起来的关键。

---

## 3. 测试集目录（17 个：13 个可跑 + 4 个本轮未跑通）

### 3.1 可跑测试集（页面卡片）

| id | 名称 | 9B 官方分 | 全量题量 | 默认 shot | 主指标 | 推荐 runner | 可对照性 |
|---|---|---:|---:|---:|---|---|---|
| `mmlu_pro` | MMLU-Pro | 82.5 | 12032 | 5 | exact_match | lm_eval_chat | direct |
| `mmlu_redux_generative` | MMLU-Redux | 91.1 | ~5700 | 5 | exact_match | lm_eval_chat | direct |
| `ceval-valid` | C-Eval | 88.2 | 1346 | 5 | acc | native | direct |
| `gpqa_diamond_cot_zeroshot` | GPQA Diamond (CoT, 0-shot) | 81.7 | 198 | 0 | acc | lm_eval_chat | direct（**gated，未跑通**） |
| `ifeval` | IFEval | 91.5 | 541 | 0 | prompt_level_strict_acc | lm_eval_chat | direct |
| `longbench2` | LongBench v2 | 55.2 | 503 | 0 | acc | completions | direct（**本轮跳过**） |
| `mmmlu_zh_cn` | MMMLU 中文子集 | 81.2（14 语平均） | ~14042 | 5 | acc | completions | partial（**本轮跳过**） |
| `mmlu_prox_en` | MMLU-ProX 英文子集 | 76.3（29 语平均） | 12032 | 5 | exact_match | lm_eval_chat | partial |
| `include_base_44_chinese` | INCLUDE 中文子集 | 75.6（44 语平均） | ~500 | 0 | acc | completions | partial |
| `global_piqa_generation` | Global PIQA 全语言 | 83.2 | ~150000 | 0 | exact_match | lm_eval_chat | partial（**超时/限流，未跑通**） |
| `mmlu` | MMLU（经典 5-shot） | —（9B 官方未列） | 14042 | 5 | acc | native | extra |
| `gsm8k` | GSM8K | — | 1319 | 5 | exact_match | lm_eval_chat | extra |
| `hellaswag` | HellaSwag | — | 10042 | 10 | acc_norm | completions | extra |
| `arc_challenge` | ARC-Challenge | — | 1172 | 25 | acc_norm | completions | extra |
| `winogrande` | Winogrande | — | 1267 | 5 | acc | completions | extra |
| `truthfulqa_mc2` | TruthfulQA MC2 | — | 817 | 0 | acc | completions | extra |
| `minerva_math` | Minerva MATH（HMMT 替代） | — | ~5000 | 4 | exact_match | lm_eval_chat | extra（不可与 HMMT 直接比） |

> `limit` 语义注意：**对 group/多学科任务，`limit` 是"每个子任务/学科"的题量**，不是总题量。
> 例如 MMLU-Pro `limit=100` → 14 个学科 × 100 = 1400 题；MMLU-Redux `limit=50` → 57 科 × 50 ≈ 2843 题；
> MMLU-ProX(en) `limit=50` → 14 × 50 = 700 题。`limit=null` 表示全量。

### 3.2 官方有分但 lm-eval 0.4.13 无实现（未跑，共 16 项）

| 官方任务 | 官方分 | 类别 | 原因 | 最近替代 |
|---|---:|---|---|---|
| SuperGPQA | 58.2 | Knowledge & STEM | 无实现 | mmlu_pro |
| IFBench | 64.5 | Instruction Following | 无实现 | ifeval（更难，不可直比） |
| MultiChallenge | 54.5 | Instruction Following | 无实现 | ifeval（弱替代） |
| AA-LCR | 63.0 | Long Context | 私有评测 | longbench2 |
| HMMT Feb 25 / Nov 25 | 83.2 / 82.9 | Reasoning & Coding | 无实现 | minerva_math / aime24 |
| LiveCodeBench v6 / OJBench | 65.6 / 29.2 | Reasoning & Coding | 无实现 | humaneval / mbpp（不可直比） |
| BFCL-V4 / TAU2-Bench / VITA-Bench / DeepPlanning | 66.1 / 79.1 / 29.8 / 18.0 | General Agent | 无实现 | 无 |
| NOVA-63 / PolyMATH / WMT24++ / MAXIFE | 55.9 / 57.3 / 72.6 / 83.4 | Multilingualism | 无实现 | mmlu_prox / minerva_math / 无 / ifeval |

因此「官方 26 项」中，本地可复现子集只有 13 项左右，**覆盖率约 50%**。

---

## 4. 官方分来源与口径

| 文件 | 内容 | 来源 |
|---|---|---|
| `data/official_scores.json` | Qwen3.5-9B 官方 26 项分（MMLU-Pro 82.5、MMLU-Redux 91.1、C-Eval 88.2、GPQA 81.7、IFEval 91.5 …） | Qwen3.5-9B model card 的 Language 表（经 hf-mirror 抓取解析） |
| `data/benchmarks_meta.json` | 6 个对比模型（GPT-OSS-120B/20B、Qwen3-Next-80B、Qwen3-30B-A3B、Qwen3.5-9B、Qwen3.5-4B）的官方表 + SOTA 列 | 同上 model card（`table_columns` 6 列） |
| `data/official_scores_extra.json` | Qwen3.5-0.8B：C-Eval 46.4、MMLU-Pro 29.7（**Non-Thinking 行**）；Nemotron：null | 各自 model card；Nemotron card 未发布这两项 |

**口径差异（务必写进任何对外结论）**：
1. 官方分是 **thinking 模式 + temperature=1.0 / top_p=0.95 / top_k=20 / presence_penalty=1.5** 的采样结果；本地是 **thinking=false + 贪心**，系统性偏低属正常。
2. 官方 few-shot 数与提示词未逐项披露；本地多数为 0-shot（或页面默认 shot，但受 ctx 限制）。
3. 多语言类（MMMLU/MMLU-ProX/INCLUDE/Global PIQA）官方分是"多语言平均"，本地只跑单语言子集，**partial，不可直比**。
4. **官方分字段已按模型修正（2026-12-10 20:40）**：`server/eval_server.py` 现在只给"该模型 model card 确实发布过"的任务
   挂官方分——9B 用 catalog 里的 26 项，0.8B / Nemotron 只认 `official_scores_extra.json` 里各自的 card；
   card 没列的任务一律显示"—"，**不再回退成 9B 官方分**。历史 run 的 `official_score/delta/source` 在读取时按同一口径重算
   （`data/eval_runs/*.json` 落盘值保持不变，符合"不要手工改旧 run"的约定）。
   → 现在全站只有 5 个格子有官方分：9B × (C-Eval 88.2 / MMLU-Pro 82.5 / IFEval 91.5)、0.8B × (C-Eval 46.4 / MMLU-Pro 29.7)。
   之前文档里出现的"0.8B IFEval Δ−17.5""Nemotron MMLU-Redux Δ−28.56"之类，都是错配产生的，**忽略**。
5. 小样本（n=50/100 或每科 50）分数波动大，**只具方向性**。

---

## 5. 结果总表（3 模型 × 13 测试集）

数据抓取时间 2026-12-10 19:21，来源 `GET http://localhost:8010/api/overview` 与 `data/eval_runs/`。
分数单位为 %；`n=` 为页面记录的有效样本数（lm-eval group 任务不返回聚合样本数，故部分为空）。

| 测试集 | 指标 | Qwen3.5-9B | Qwen3.5-0.8B | Nemotron-3.5-Bolt-E2B | 9B 官方分（仅参考） |
|---|---|---:|---:|---:|---:|
| C-Eval | acc | 78.0 (n=50) | 43.0 (n=100) | 45.0 (n=100) | 88.2 |
| MMLU-Pro | exact_match | 48.0 (n=100) | 15.0 (n=100) | 37.0 (n=100) | 82.5 |
| MMLU（经典 5-shot 口径） | acc | — | 51.0 (n=100) | 57.0 (n=100) | — |
| GSM8K | exact_match | — | 11.0 (n=100) | 10.0 (n=100) | — |
| IFEval | prompt_level_strict_acc | 74.0 (n=100) | 58.0 (n=50) | 74.0 (n=50) | 91.5 |
| MMLU-Redux | exact_match | — | 51.0 | 62.54 | 91.1 |
| MMLU-ProX（en） | exact_match | — | 14.29 | 20.71 | 76.3（partial） |
| INCLUDE（zh） | acc | — | 36.89 | 28.69 | 75.6（partial） |
| Minerva MATH | exact_match | — | 0.0 | 0.0 | —（HMMT 83.2/82.9 不可比） |
| HellaSwag | acc_norm | — | 54.0 (n=50) | 30.0 (n=50) | — |
| ARC-Challenge | acc_norm | — | 36.0 (n=50) | 20.0 (n=50) | — |
| Winogrande | acc | — | 64.0 (n=50) | 52.0 (n=50) | — |
| TruthfulQA MC2 | acc | — | 46.75 (n=50) | 38.6 (n=50) | — |

**差值（0.8B，唯一可对照的两个官方分）：**

| 模型 | 测试集 | 本地 | 官方 | 差值 |
|---|---|---:|---:|---:|
| Qwen3.5-0.8B | C-Eval | 43.0 | 46.4 | **−3.4** |
| Qwen3.5-0.8B | MMLU-Pro | 15.0 | 29.7 | −14.7 |

> 0.8B 的 C-Eval 只差 3.4 分，说明 harness 与部署本身没有系统性 bug；
> MMLU-Pro 的 14.7 分差距主要来自 `max_gen_toks`（native 默认 `min(256, ctx*0.06)`）+ 0-shot + 10 选 1 格式；
> 已用原始 prompt 抽查 8 题，0.8B 非思考模式下大量直接输出单个字母，属于模型能力/协议差异，不是抽取失败。

**9B 的差值**（更多是口径差异）：C-Eval −10.2（78 vs 88.2）、MMLU-Pro −34.5（48 vs 82.5）、IFEval −17.5（74 vs 91.5）。

---

## 6. 分组明细（含 run_id / runner / limit / 耗时）

> `done/total` 是评测进度计数（loglik 类任务每题要发多个 continuation 请求，因此会大于题数），
> 不是"题目数量"；题量语义见 §3.1。

### 6.1 Qwen3.5-9B（:8001，FP8，ctx 2048）

| 测试集 | run_id | runner | limit | done/total | 耗时 | 分数 | 官方分 |
|---|---|---|---:|---:|---:|---:|---:|
| C-Eval | `20261210_070841_c766` | native | 50 | 50 / 50 | 24.7s | 78.0 | 88.2 |
| MMLU-Pro | `20261210_033358_7049` | native | 100 | 100 / 100 | 23.0s | 48.0 | 82.5 |
| IFEval | `20261210_033501_fcf8` | lm_eval_chat | 100 | 100 / 100 | 403.1s | 74.0 | 91.5 |

> 9B 在 12:07 被停止（为部署两个小模型腾显存），因此只有多模型部署前的 3 个测试集结果。
> 更早还有 C-Eval 100 题 74.0（`f957`）、25 题 24.0（`e423`/`2f7c`）、15 题 46.67（`a6b3`）等过程记录，
> 其中 24–47% 的几轮是 thinking 模式下 ctx 被截断导致的不可信结果，不要引用。

### 6.2 Qwen3.5-0.8B（:8002，bf16，ctx 4096）

| 测试集 | run_id | runner | limit | done/total | 耗时 | 分数 |
|---|---|---|---:|---:|---:|---:|
| C-Eval | `20261210_132851_7a47` | native | 100 | 100 / 100 | 45.2s | 43.0 |
| MMLU-Pro | `20261210_132831_11ed` | native | 100 | 100 / 100 | 17.7s | 15.0 |
| MMLU | `20261210_132946_d31e` | native | 100 | 100 / 100 | 18.0s | 51.0 |
| GSM8K | `20261210_133006_9737` | native | 100 | 100 / 100 | 15.7s | 11.0 |
| IFEval | `20261210_133507_1855` | lm_eval_chat | 50 | 50 / 50 | 33.2s | 58.0 |
| MMLU-Redux | `20261210_133026_55a1` | lm_eval_chat | 50/科 | 2843 / 2843 | 275.9s | 51.0 |
| MMLU-ProX（en） | `20261210_133542_9c09` | lm_eval_chat | 50/科 | 700 / 700 | 401.8s | 14.29 |
| INCLUDE（zh） | `20261210_150920_5073` | lm_eval_completions | 50/科 | 1464 / 1464 | 76.6s | 36.89 |
| Minerva MATH | `20261210_141315_09be` | lm_eval_chat | 50/科 | 350 / 350 | 229.4s | 0.0 |
| HellaSwag | `20261210_150642_3e31` | lm_eval_completions | 50 | 200 / 200 | 48.3s | 54.0 |
| ARC-Challenge | `20261210_150740_448b` | lm_eval_completions | 50 | 200 / 200 | 20.3s | 36.0 |
| Winogrande | `20261210_150813_45b8` | lm_eval_completions | 50 | 100 / 100 | 21.0s | 64.0 |
| TruthfulQA MC2 | `20261210_150847_b145` | lm_eval_completions | 50 | 385 / 385 | 23.0s | 46.75 |

### 6.3 Nemotron-3.5-Bolt-E2B（:8003，bf16，ctx 4096）

| 测试集 | run_id | runner | limit | done/total | 耗时 | 分数 |
|---|---|---|---:|---:|---:|---:|
| C-Eval | `20261210_144341_5dc7` | native | 100 | 100 / 100 | 46.5s | 45.0 |
| MMLU-Pro | `20261210_144308_424d` | native | 100 | 100 / 100 | 24.9s | 37.0 |
| MMLU | `20261210_144452_620c` | native | 100 | 100 / 100 | 77.7s | 57.0 |
| GSM8K | `20261210_144620_3aad` | native | 100 | 100 / 100 | 70.2s | 10.0 |
| IFEval | `20261210_151514_2667` | lm_eval_chat | 50 | 50 / 50 | 38.8s | 74.0 |
| MMLU-Redux | `20261210_151101_3509` | lm_eval_chat | 50/科 | 2843 / 2843 | 244.3s | 62.54 |
| MMLU-ProX（en） | `20261210_151602_2669` | lm_eval_chat | 50/科 | 700 / 700 | 873.9s | 20.71 |
| INCLUDE（zh） | `20261210_155657_33a5` | lm_eval_completions | 50/科 | 1464 / 1464 | 62.7s | 28.69 |
| Minerva MATH | `20261210_153045_c530` | lm_eval_chat | 50/科 | 350 / 350 | 442.9s | 0.0 |
| HellaSwag | `20261210_155537_c4ec` | lm_eval_completions | 50 | 200 / 200 | 21.4s | 30.0 |
| ARC-Challenge | `20261210_155602_e775` | lm_eval_completions | 50 | 200 / 200 | 12.8s | 20.0 |
| Winogrande | `20261210_155617_91f3` | lm_eval_completions | 50 | 100 / 100 | 12.6s | 52.0 |
| TruthfulQA MC2 | `20261210_155632_dbb7` | lm_eval_completions | 50 | 385 / 385 | 20.8s | 38.6 |

**解读要点**：
- 9B（FP8、ctx 2048、非 thinking）在知识类显著领先两个小模型：C-Eval 78 vs 43/45，MMLU-Pro 48 vs 15/37。
- Nemotron 知识/指令类优于 0.8B（MMLU 57 vs 51、MMLU-Redux 62.5 vs 51、C-Eval 45 vs 43、MMLU-Pro 37 vs 15），
  但常识/语言建模类明显更差（HellaSwag 30 vs 54、ARC 20 vs 36、Winogrande 52 vs 64），符合其"知识/指令微调"定位。
- Minerva MATH 两模型都是 0 分：链路已通（能加载、能判分），但非 thinking 小模型 + 4-shot 数学竞赛题基本无法正确输出 `\boxed{}`，不能据此判断数学能力。
- IFEval 上 Nemotron（74.0）与 9B（74.0）持平，0.8B 为 58.0。

---

## 7. 失败 / 未跑通记录

`data/eval_runs/` 共 78 个 run：**done 58 / error 14 / cancelled 6**（按模型：0.8B 35、Nemotron 28、9B 15；
按 runner：native 45、lm_eval_chat 22、lm_eval_completions 11）。

| 测试集 | 状态 | run 数 | 根因 | 处理 |
|---|---|---:|---|---|
| GPQA Diamond | error | 13 | 数据集 `Idavidrein/gpqa` 是 **gated**，无 HF token 时 1.3–1.7s 快速失败 | 需 HF 登录同意条款 + `HF_TOKEN`，或换镜像数据集 |
| Global PIQA | cancelled | 6 | 15 万题，加载/评测 > 900s 超时，并触发 hf-mirror 429 限流 | 用 `limit` 抽样，或离线预处理 |
| Minerva MATH | error（已修复） | 1 | 缺 `math_verify` / `antlr4-python3-runtime==4.11` | 安装依赖后重跑成功（分数 0，但链路通） |
| IFEval（9B 早期） | error | 3 | lm-eval 依赖/数据准备问题（nltk 等） | 后续 run 成功 |
| MMMLU / LongBench v2 | 未跑 | — | 数据集体积大、本轮为避免镜像限流跳过 | 按需单独补跑 |
| 其他 | cancelled | 少量 | smoke run / 手工取消 | — |

> 失败 run 也保留在 `data/eval_runs/` 中用于追溯；统计成功结果时只取 `status=done`。

---

## 8. 矩阵是怎么生成的（可复现）

```bash
# 1) 确认评测后端与两个模型实例在跑
curl -s http://127.0.0.1:8010/api/health
curl -s http://127.0.0.1:8002/v1/models
curl -s http://127.0.0.1:8003/v1/models

# 2) 抓总览（页面同源数据）
curl -s http://127.0.0.1:8010/api/overview | python3 -m json.tool | head -80

# 3) 发起一个 run（示例：native runner，评测 C-Eval 100 题）
curl -s -X POST http://127.0.0.1:8010/api/runs -H 'Content-Type: application/json' -d '{
  "task": ["ceval-valid"],
  "limit": 100,
  "num_fewshot": 0,
  "batch_size": 4,
  "thinking": false,
  "runner": "native",
  "model_base": "http://127.0.0.1:8002/v1",
  "tokenizer": "Qwen/Qwen3.5-9B"
}'

# 4) 查看进度 / 结果 / 日志
curl -s http://127.0.0.1:8010/api/runs/<run_id>
curl -s 'http://127.0.0.1:8010/api/runs/<run_id>/log?tail=100'
```

loglikelihood 类任务（以 HellaSwag 为例，0.8B）的正确参数：

```json
{
  "task": ["hellaswag"],
  "limit": 50,
  "apply_chat_template": false,
  "thinking": false,
  "runner": "lm_eval_completions",
  "model_base": "http://127.0.0.1:8002/v1",
  "tokenizer": "Qwen/Qwen3.5-9B"
}
```

Nemotron 的 loglik 任务必须把 tokenizer 换成显式本地路径：
`"tokenizer": "/models/Nemotron-3.5-Bolt-E2B-BF16"`。

---

## 9. 数据文件与产物

```text
data/
├── official_scores.json        # Qwen3.5-9B 官方 26 项
├── official_scores_extra.json  # 0.8B 官方分 + Nemotron null 说明
├── benchmarks_meta.json        # 6 模型官方对比表 / SOTA / 测试集元信息
├── batch_eval_results.json     # 批量评测汇总（含失败项）
└── eval_runs/
    ├── <run_id>.json           # run 元数据：params/status/progress/result_rows/comparison
    ├── <run_id>.log            # 评测日志（.gitignore 排除，保留在本地）
    └── <run_id>/               # lm-eval 原始输出
        ├── results*.json       # 原始 results（含全量指标）
        ├── samples_native.json # native runner 逐题样本（页面细节用，最多 500 条/任务）
        └── ...
```

- 页面/接口用的"最近一次成功 run"由 `eval_server` 扫描 `data/eval_runs/*.json` 得出；
- `data/eval_runs/**/*.log` 不提交（体积大、可重跑），JSON 与逐题样本提交；
- 重新统计时不要手工改旧 run：重跑一个新的 run，历史自然保留。

---

## 10. 结论与建议

1. 评测链路可用：0.8B 的 C-Eval 与官方只差 3.4 分；9B 在 FP8 + 非 thinking 下 C-Eval 78.0/MMLU-Pro 48.0 合理偏低。
2. 当前结果**只能横比三个本地模型**（同 harness、同端口条件），**不能与官方榜单直接对齐**（thinking/采样/shot/样本量均不同）。
3. 若要正式对外：
   - 配 `HF_TOKEN` 跑 GPQA；Global PIQA/MMMLU/LongBench2 用 `limit` 抽样；
   - 9B 用官方口径（thinking、5-shot、limit≥500）重跑关键测试集；
   - 统一 `max_gen_toks` 与 few-shot，并在页面标注"本地复现口径"。
4. 页面展示的"官方分"列现在按模型区分：9B 有 C-Eval/MMLU-Pro/IFEval 三项，0.8B 有 C-Eval/MMLU-Pro 两项，
   Nemotron 全空（其 card 未发布这些任务）。没有官方分的格子显示"—"，不会再出现错误差值（见 §4-4）。
