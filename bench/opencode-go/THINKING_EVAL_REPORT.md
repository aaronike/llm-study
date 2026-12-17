# OpenCode Go · DeepSeek V4.1 Flash thinking-on 五集决策评测

- 日期：2026-12-17
- 目的：在 **OpenCode Go** 上用 **thinking 开启模式**（默认 reasoning effort = high）重跑同一组
  5 个 decision 测试集，比较它与 thinking-off、Strata+Qwen、Nemotron-3.5-Decision-8B 及 JEV 公开参考；
  同时跟踪 token、套餐用量与预算。
- 评测页：<http://localhost:8000/study/eval#decision-compare>
- 页面数据快照：[`docs/data/decision-evals.json`](../../docs/data/decision-evals.json)
- 相关报告：[thinking-off 对照](EVAL_REPORT.md)、[Strata+Qwen 对照](../qwen4-strata/EVAL_REPORT.md)、
  [Nemotron-3.5-Decision-8B 部署](../nemotron-decision/REPORT.md)

## 1. 结论与预算

**5 集全量 thinking-on 运行在 3 亿 token 预算内完成，实测 32,734,730 tokens。**

| 项目 | 数值 |
|---|---:|
| 完整 5 集干净运行（API usage） | **32,734,730 tokens** |
| 输入 tokens | 29,318,491（其中缓存 11,340,283） |
| 输出 tokens | 3,416,239（其中 reasoning 3,351,150） |
| API 调用记录 | 32,018（31,804 个问题组 + 214 次重试） |
| 相对 thinking-off（28,157,152） | +4,577,578 tokens（+16.3%） |
| 相对 3 亿预算 | 10.9% |
| 完整运行时间 | 21:03:18–22:29:04（1 小时 25 分 46 秒，WSL 本地时间） |

分测试集的 token（API usage，含该任务内的重试）：

| 测评集 | 问题组 | 调用 | 输入 | 其中缓存 | 输出 | 其中 reasoning | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| When2Call | 3,652 | 3,654 | 3,351,574 | 1,152 | 499,042 | 489,869 | 3,850,616 |
| BANKING77 | 3,080 | 3,080 | 2,358,521 | 0 | 292,966 | 286,804 | 2,651,487 |
| CLINC150+OOS | 5,500 | 5,500 | 5,566,414 | 0 | 352,798 | 341,797 | 5,919,212 |
| EvalSafe O*NET | 7,500 | 7,712 | 13,572,744 | 8,114,037 | 1,471,900 | 1,457,294 | 15,044,644 |
| JevBench-mini | 12,072 | 12,072 | 4,469,238 | 3,225,094 | 799,533 | 775,386 | 5,268,771 |
| **合计** | **31,804** | **32,018** | **29,318,491** | **11,340,283** | **3,416,239** | **3,351,150** | **32,734,730** |

- 适配器侧 `failed_requests=0`；OpenCode Go 返回的 `allowance` 合计 **$2.8683**，
  `list_cost` 合计 **$4.7805**（都是 Go 的计费/额度口径，不是另行支付金额）。
- `--max-total-tokens 300000000` 预算保护未触发。另有 2 次直连 thinking 参数探针
  （548 tokens）不在上表；没有 pilot 或中止重跑。
- 套餐用量 `/v1/usage`：运行前 rolling 0%、weekly 22%、monthly 16%；运行后
  rolling 24%、weekly 31%、monthly 20%，状态均为 `ok`。
- 与此同时 thinking-off 的运行 token 为 28,157,152；Qwen 为 30,686,453。
  三条基线均远低于 3 亿。

## 2. 运行配置

- 接口：OpenCode Go Chat Completions
  `https://opencode.ai/inference/go/openai/v1/chat/completions`；模型 `deepseek-v4.1-flash`
  （DeepSeek V4.1 Flash 1214，开源权重）。
- 推理参数：`thinking.type=enabled`，不传 `reasoning_effort`，因此使用 API 默认
  **reasoning effort = high**；`temperature=0`、`top_p=1.0`、`max_tokens=4096`、
  无 few-shot；并发 16。
- 题目渲染、选项编号、解析与 one-hot 回填完全复用 thinking-off / Qwen 的 `/v1/systemone` 适配层；
  仍是“聊天模型只返回一个选项编号，适配层回填 one-hot”的概率口径。
- 新的适配器进程监听 8005，使用独立的调用日志、独立结果 tag，未覆盖 thinking-off 结果：
  - 适配器脚本：`bench/opencode-go/scripts/deepseek_systemone_adapter.py`
  - 运行脚本：`bench/opencode-go/scripts/run_deepseek_thinking_decision_evals.sh`
  - 五集结果 tag：`deepseek-v4.1-flash-thinking`、`deepseek-v4.1-flash-thinking-min`、
    `deepseek-v4.1-flash-thinking-grouped`、`jevbench-mini-deepseek-thinking`
- JevBench 用 `per_replica=16` 与引擎并发 16 对齐；`summary.json` 记录
  `concurrency=16`、`per_replica=16`，`errors=[]`、`truncated_by_budget=false`。
- 运行结束时适配器已停止，临时 API key 文件已删除；key 未写入仓库或日志。

## 3. 全量结果

每个测试集均为完整测试集（误差/失败字段见各行说明；thinking-on 的 205 个解析回退见 §4）：

| 测评集 | Nemotron-3.5-Decision-8B 本机 | Strata+Qwen 本机 | DeepSeek thinking off | DeepSeek thinking on | JEV 公开 | 官方参考 |
|---|---:|---:|---:|---:|---:|---:|
| When2Call | 90.83% | 60.35% | 67.50% | **78.40%** | 81.65% | 91.48% |
| BANKING77 | macro-F1 89.23%（acc 89.29%） | macro-F1 72.45%（acc 73.28%） | macro-F1 76.77%（acc 77.79%） | **macro-F1 80.27%（acc 80.94%）** | 79.94% | 91.53% |
| CLINC150+OOS | macro-F1 95.73%（acc 95.09%） | macro-F1 79.34%（acc 79.11%） | macro-F1 88.19%（acc 87.51%） | **macro-F1 91.93%（acc 91.33%）** | 90.28% | 96.68% |
| EvalSafe O*NET | overall 0.8706；argmax 75.61% | overall 0.8058（one-hot）；argmax 74.60% | overall 0.8411（one-hot）；argmax 80.07% | overall **0.8628**（one-hot）；argmax **85.55%** | 0.9339 | AA 83（异口径） |
| JevBench-mini | coherence 0.8579；base acc 91.80% | coherence 0.8480；base 86.74% | coherence 0.8800；base 90.87% | coherence **0.8911**；base **92.05%** | — | — |

补充：

- JevBench thinking-on 的 base accuracy 92.05% 为 1,784/1,938（仅已知 gold 的 base 题）；
  EvalSafe argmax accuracy 85.55% 为 6,416/7,500；
  When2Call 正确 2,863/3,652。
- EvalSafe thinking-on by_kind：score 0.88597、noul 0.92303、choice 0.77935。
- BANKING77 / CLINC150 / JevBench 的 thinking-on 未触发重试；When2Call 触发 2 次、
  EvalSafe 触发 212 次（见 §4）。
- Qwen / DeepSeek（off 与 on）的 EvalSafe overall 与 JevBench coherence 是 one-hot
  概率代入同一计分器的结果；小字 argmax/base accuracy 是硬标签辅助指标。

## 4. 上游 content_filter、重试与回退

本次 thinking-on 出现了 thinking-off 没有的解析重试：

- 31,804 个问题组中 214 个发生了一次自动重试：**When2Call 2 个，EvalSafe 212 个**。
- 重试后 9 个成功（均在 EvalSafe）；其余 **205 个问题组**仍得到空文本，适配器按原有
  `parse_retries` 规则回退到**首选项**并继续计分。逐条 record：
  - 上游 `finish_reason=content_filter` 共 407 次 API 调用（EvalSafe 405、When2Call 2）；
  - `finish_reason=length`（达到 `max_tokens=4096`）共 12 次 API 调用（EvalSafe 10、When2Call 2）；
  - `parse_failure` 事件共 205 条（EvalSafe 203、When2Call 2）。
- EvalSafe 的 203 条集中在 **4 个完整 case**（各 50 题）加 3 个单题；
  When2Call 的 2 条回退包含 1 个 content_filter 组（两次调用均被过滤）和 1 个 length 组
  （两次调用均达到 4096 上限）。
- **各任务 summary 的 `errors=0` 是“最终都有回退答案”的结果，不代表这 205 题得到了
  模型的有效回答**。thinking-on 的 EvalSafe 主值/argmax 及 When2Call 两题包含这些回退，
  因此应视为 provider 安全过滤/输出上限影响下的下界。
- 敏感性仅供理解影响：从 EvalSafe 去掉 203 个回退题重算，overall 为 **0.8771**、
  argmax 为 **87.26%**（非正式口径，不能直接与完整 7,500 题的其它列比较）。
  EvalSafe 的 203 条回退中有 200 条集中在 4 个完整 case，故该项比较受 OpenCode Go 的上游过滤影响明显；
  BANKING77 / CLINC150 / JevBench 没有此问题。

## 5. 与 thinking-off 及其它基线的关系

1. **thinking 开启对 DeepSeek 本机五个主指标都有提升**：
   When2Call 67.50 → 78.40%（+10.90 pp）；BANKING77 macro-F1 76.77 → 80.27%（+3.50 pp）；
   CLINC150 macro-F1 88.19 → 91.93%（+3.74 pp）；EvalSafe overall 0.8411 → 0.8628
   （+2.17 pp，含回退）；JevBench coherence 0.8800 → 0.8911（+1.11 pp）。
   若排除 EvalSafe 的回退题，EvalSafe 提升更大（0.8771）。
2. **Nemotron-3.5-Decision-8B 的四个主指标仍更高**：它在 When2Call、BANKING77、CLINC150、
   EvalSafe overall 上高于 thinking-on 的原始值；但 thinking-on 在 JevBench coherence
   （0.8911 vs 0.8579）和 JevBench base accuracy（92.05% vs 91.80%）上更高，
   EvalSafe argmax accuracy 也明显更高（85.55% vs 75.61%）。EvalSafe 原始 overall 的
   0.0078 差距受 4 个被过滤 case 影响，不能直接当作纯模型能力差。
3. **相对 JEV 公开参考是混合结果**：thinking-on 的 macro-F1 在 BANKING77
   （80.27% vs 79.94%）和 CLINC150（91.93% vs 90.28%）高于公开 JEV 1.14 参考，
   但 When2Call（78.40% vs 81.65%）和 EvalSafe（0.8628，敏感性 0.8771，均低于 0.9339）
   仍低于 JEV；JevBench 公开榜未收录 TypeSafe Jev 条目。JEV 未在本机运行。
4. **相对 thinking-off 的 token 代价**：增加 4,577,578 tokens（+16.3%），
   大部分来自 reasoning（3,351,150 输出 tokens）。完整运行仍只有 3 亿预算的约 10.9%。
   2 次 When2Call 回退与 EvalSafe 的过滤/截断也计入了该 token 数字。
5. **耗时**：五个任务分别约 936.8 / 420.9 / 744.8 / 1,352.1 / 1,685.8 s；
   完整运行墙钟 1 小时 25 分 46 秒（并发 16）。thinking-off 的墙钟包含一次中止的
   JevBench 重试间隔，不能拿两者直接做速度结论；本报告只把耗时作为复现记录。

## 6. 限制

- 单次采样；`temperature=0` 不保证 reasoning 输出完全确定，thinking 模式也不是
  best-of-N 或自一致性投票。
- EvalSafe 的 4 个 case 受 OpenCode Go 上游 `content_filter` 全量拦截，另有 3 个单题；
  这 203 个 EvalSafe 问题以首选项回退计分。任何提供商内容过滤器/路由差异都会改变
  EvalSafe 的分数；本次局部敏感性结果不能替代完整评测。
- `max_tokens=4096` 对 12 次调用发生截断；When2Call 有 2 组最终回退。该上限是
  预算保护与生成空间之间的取舍，不是模型最大输出限制。
- system prompt / 选项 / 数据集 / one-hot 回填与 thinking-off 相同；无 few-shot。
  EvalSafe / JevBench 的 one-hot 口径不代表概率校准。
- OpenCode Go 为托管 API，底层量化、安全过滤与部署未公开；本轮没有官方
  Decision Index 提交，没有运行 JEV，也没有跑 reasoning effort=low/max 的对照。

## 7. 复现与文件

- 启动适配器（示例；实际 key 由 `--api-key-file` 提供，不写入仓库）：

```bash
/opt/venv/bin/python bench/opencode-go/scripts/deepseek_systemone_adapter.py \
  --port 8005 --api-key-file /path/to/opencode-go.api_key \
  --call-log bench/opencode-go/logs/deepseek-thinking-adapter-calls.jsonl \
  --max-total-tokens 300000000 --thinking enabled --max-tokens 4096
```

- 全量运行：`DEEPSEEK_CONCURRENCY=16 bash bench/opencode-go/scripts/run_deepseek_thinking_decision_evals.sh all`
- Token 汇总：
  `summarize_token_usage.py --call-log .../deepseek-thinking-adapter-calls.jsonl --eval-log-dir .../results/thinking/eval-logs --write .../results/thinking/deepseek-thinking5-token-usage.json`
- 结果数据：`bench/nemotron-decision/results/{when2call,banking77,clinc150,evalsafe}/deepseek-v4.1-flash-thinking*`、
  `bench/nemotron-decision/results/jevbench-mini-deepseek-thinking/`。
- 运行与用量快照：`bench/opencode-go/results/thinking/`（含 `opencode-go-usage-before.json`、
  `opencode-go-usage-after.json`、`adapter-usage-before.json`、`adapter-usage-after.json`、
  `eval-logs/`）。调用日志：`bench/opencode-go/logs/deepseek-thinking-adapter-calls.jsonl`。
- 页面生成：`bench/qwen4-strata/scripts/build_decision_eval_json.py`；
  生成 `docs/data/decision-evals.json` 与
  `bench/qwen4-strata/results/decision-evaluation-audit.json`。
- 公开来源：[OpenCode Go 文档](https://opencode.ai/docs/console/go/)、
  [DeepSeek thinking mode 文档](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)。
