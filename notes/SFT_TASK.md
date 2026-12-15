# 小型 SFT 任务设计：SmolLM2-135M-Instruct · 本机 vLLM 控制台 FAQ 问答

> 状态：**设计（尚未训练）** · 2026-12-15
> 相关：`server/model_registry.json`、`notes/SESSION_HANDOFF.md` §2、`docs/tuning.html` §16（多 LoRA）
> 环境事实：RTX 4070 Ti SUPER 16GB · WSL2 · `/opt/venv`（torch 2.14.0、transformers 5.25.1、datasets 5.2.0、vllm 0.35.0；**未装 peft/trl/accelerate**）
> 模型权重在 `/models`：`SmolLM2-135M-Instruct`（未注册进控制台）、`Qwen3.5-0.8B`、`Qwen3.5-9B`、`Nemotron-3.5-Bolt-E2B-BF16`

## 0. 一句话

让 `SmolLM2-135M-Instruct` 通过约 5 分钟的微型 SFT，学会**用固定 JSON 格式回答本机 vLLM 控制台的部署事实**
（模型 / 端口 / ctx / 量化 / KV 预算 / 未知模型），并用**没见过的问法**做 before/after 评测——任务小到能在 16GB 卡上反复跑，
又完整覆盖「数据构造 → 训练 → 评测 → 服务化」的 SFT 闭环。

## 1. 为什么选这个任务

| 要求 | 这个任务怎么满足 |
|---|---|
| 小：几分钟、几 GB 显存 | 135M 全参 SFT：权重 bf16 ≈ 0.27GB，AdamW 状态 fp32 ≈ 2.2GB，激活很小 → 峰值 < 4GB；数据 ~200 条，3 epoch 几分钟跑完 |
| 数据可本地生成、可复现 | 全部事实来自仓库里的 `server/model_registry.json`（3 个模型 × 端口/ctx/量化/KV 预算），脚本按模板生成 JSONL，种子固定 |
| 可验证 | 输出是 JSON，评测直接做「JSON 合法 + 字段全对」，不是靠人看生成质量 |
| 能防止「背答案」自欺 | 训练/测试用**互不相交的问法模板**，测的是对新问法的泛化；同时保留 base 模型基线 |
| 与项目直接相关 | 答案就是控制台自己的部署事实，模型用规则就能校验对错；后续可做 LoRA 接入 vLLM / 进评测页 |

## 2. 任务定义

**输入**：一条中文自然语言问题（system 提示固定为「只输出 JSON，不要解释」）。
**输出**：一个 JSON 对象，字段固定、值为注册表中的事实或 `bf16`/`fp8_per_tensor`。

| 意图 | 问题示例 | 期望输出（schema） |
|---|---|---|
| `port` | 「qwen3.5-0.8b 跑在哪个端口？」 | `{"model":"qwen3.5-0.8b","port":8002}` |
| `ctx` | 「Nemotron 的上下文长度是多少？」 | `{"model":"nemotron-3.5-bolt-e2b","ctx":4096}` |
| `quant` | 「哪个模型用了 FP8？」/「qwen3.5-9b 的量化方式？」 | `{"model":"qwen3.5-9b","quantization":"fp8_per_tensor"}` / 对 0.8B 为 `{"model":"qwen3.5-0.8b","quantization":"bf16"}` |
| `kv` | 「9B 的 KV 预算是多少？」 | `{"model":"qwen3.5-9b","kv_cache_memory":1200000000}` |
| `unknown` | 「 llama3 在这里的端口？」（注册表里没有） | `{"error":"unknown_model"}` |

**事实来源（`server/model_registry.json`，2026-12-15）**

| name | label | port | ctx | quantization | kv_cache_memory | gpu_util |
|---|---|---|---|---|---|---|
| `qwen3.5-9b` | Qwen3.5-9B | 8001 | 2048 | `fp8_per_tensor` | 1200000000 | 0.90 |
| `qwen3.5-0.8b` | Qwen3.5-0.8B | 8002 | 4096 | `null` → 输出 `bf16` | 600000000 | 0.18 |
| `nemotron-3.5-bolt-e2b` | Nemotron-3.5-Bolt-E2B | 8003 | 4096 | `null` → 输出 `bf16` | 1000000000 | 0.62 |

> 注意：`null` 的语义是「没开量化（bf16 原生）」，生成数据时显式写成 `"bf16"`，不要输出 null；
> `qwen3.5-9b` 当前**离线**（显存不够），但它是注册表事实，任务只考事实，不考在线状态。

**训练样本格式**（JSONL，一行一条，chat 模板由 tokenizer 应用）：

```json
{"messages": [
  {"role": "system", "content": "你是本机 vLLM 控制台的问答助手。只输出一个 JSON 对象，不要解释。"},
  {"role": "user", "content": "qwen3.5-0.8b 跑在哪个端口？"},
  {"role": "assistant", "content": "{\"model\":\"qwen3.5-0.8b\",\"port\":8002}"}
]}
```

## 3. 数据集设计（约 190 条）

### 3.1 生成方式

`scripts/sft/make_dataset.py`（待实现）：

1. 读 `server/model_registry.json`（并把事实快照存入 `data/sft/facts.json`，记录 git commit）；
2. 对每个 (model, intent) 组合，从**问法模板池**抽句子（每意图 ≥ 10 个同义模板，含中英混写、口语化）；
3. `unknown` 类：随机取 30 个不在注册表里的模型名（`llama3`、`mistral-7b`…）；
4. 按**模板**而不是按样本切分 train/dev/test（同一模板只出现在一个 split），保证测试问法没见过；
5. 固定随机种子 `seed=42`；输出 `data/sft/faq_{train,dev,test}.jsonl`。

**规模建议**

| split | 组成 | 条数 |
|---|---|---:|
| train | 3 模型 × 4 意图 × 8 模板 = 96；unknown × 24 | 120 |
| dev | 3 × 4 × 2 = 24；unknown × 8 | 32 |
| test | 3 × 4 × 2 = 24；unknown × 8 | 32 |
| 合计 | | **184** |

（问法模板池行数建议写 20+ 个通用句式，再用占位符替换模型名；这样 8/2/2 的划分很容易。）

### 3.2 防泄漏 / 防走捷径

- 训练与测试的**问法模板不相交**；模型名集合相同（要考的是「把对的事实填进对的字段」）。
- 答案里的字段顺序固定（与 schema 一致），避免「字段顺序」这种无关特征被当成信号；
- 数据生成后立即跑一次 `python3 scripts/sft/check_dataset.py`：同问题不同答案 = 0、train∩test 问题 = 0、JSON 可解析 = 100%。

## 4. 训练方案

### 4.1 方案选择

- **首选：全参 SFT**（135M 参数小，不需要 peft；只需已装的 `transformers` + `datasets` + `torch`）。
  最简单、无额外依赖、显存/时间都够。
- 备选：LoRA（需要 `pip install peft`，建议之后补），见 §4.4。

### 4.2 超参与资源预算

| 项 | 值 |
|---|---|
| 基座 | `/models/SmolLM2-135M-Instruct` |
| 最大序列长度 | 256（问题+答案都短；system 提示固定） |
| batch / 梯度累积 | 4 × 4（有效 batch 16） |
| epoch | 3（约 23 optimizer steps/epoch） |
| lr | 5e-5，cosine，warmup 3% |
| 精度 | bf16 autocast（权重保存 fp32 或 bf16 由脚本定；不建议 fp16） |
| 优化器 | AdamW，weight_decay 0.01，grad clip 1.0 |
| seed | 42 |
| 预计显存 | 权重 0.27GB + 梯度 ~0.27GB + AdamW 状态 ~2.2GB + 激活 → **< 4GB**（16GB 卡余量充足） |
| 预计耗时 | 184 条 × 3 epoch，几分钟以内 |
| 产出 | `outputs/sft-vllm-faq/`（模型权重 + tokenizer + `train_metrics.json`） |

### 4.3 训练要点（教学向注释）

- SFT 的 loss **只在 assistant 回复的 token 上计算**（prompt 部分 label 置 -100）；否则模型会学「怎么问」而不是「怎么答」。
- 用 tokenizer 的 chat template 编码整段对话；**不要自己拼字符串**（避免和推理侧模板不一致）。
- 小数据上过拟合很正常：观察 train loss 降到接近 0 是预期的；应看 **dev/test** 的 exact-match，而不是 train loss。
- 保存每 epoch 的 dev 指标；选 dev 最好的 checkpoint，不用 test 选模型（test 只用于最终报告）。

### 4.4 可选：LoRA（后续）

- 需要 `peft`：`pip install peft`（建议用清华源；`peft` 很小）。
- 配置建议：`r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`（SmolLM2 的 Llama 式命名，实际以 `print(model)` 的模块名为准验证）；
- 收益：显存更低、可产出几十 MB 的 adapter，能配合 vLLM `--enable-lora` 做「一份底座 + 多 adapter」；
- 对本任务不是必需：全参 135M 更快更简单。

### 4.5 建议的命令（脚本待实现）

```bash
cd /mnt/c/Users/admin/Documents/llm-study
# 1) 生成数据（读注册表，不联网）
/opt/venv/bin/python scripts/sft/make_dataset.py --out data/sft --seed 42

# 2) 训练（WSL；不需要 vLLM/模型实例在线）
/opt/venv/bin/python scripts/sft/train_sft.py \
    --model /models/SmolLM2-135M-Instruct \
    --train data/sft/faq_train.jsonl --dev data/sft/faq_dev.jsonl \
    --out outputs/sft-vllm-faq --epochs 3 --lr 5e-5

# 3) 评测（base vs SFT，greedy）
/opt/venv/bin/python scripts/sft/eval_sft.py \
    --model /models/SmolLM2-135M-Instruct --data data/sft/faq_test.jsonl
/opt/venv/bin/python scripts/sft/eval_sft.py \
    --model outputs/sft-vllm-faq --data data/sft/faq_test.jsonl
```

（`scripts/sft/` 目录与脚本**尚未创建**——本文件是设计稿；实施时按上面的接口补。）

## 5. 评测方案

| 指标 | 定义 |
|---|---|
| `json_valid` | 输出能被 `json.loads` 解析的比例（允许先 strip 空白/code fence） |
| `exact_match` | 解析后的 dict 与 gold dict 完全相等（键集合、值、类型都相等） |
| `field_acc` | 逐字段准确率（model / port / ctx / quantization / kv_cache_memory / error） |
| 分组 | 按 intent 分组报告（port/ctx/quant/kv/unknown） |
| 对比 | base 模型 vs SFT 模型，同一 test 集、同一解码设置（greedy，`max_new_tokens=64`） |

**解码**：`do_sample=False`、`max_new_tokens=64`；生成后截到第一个完整 JSON 对象再解析（或让模型只生成一条）。
**基线预期**：135M base 模型大概率无法稳定输出 JSON（`json_valid` 低）或者字段值乱填；SFT 后应接近 100% exact_match
（当前 prompt 很短、事实只有 3 个模型——若 SFT 后仍低，先怀疑数据/模板/label 掩码，再怀疑模型容量）。

**写进 SFT 报告的最小内容**：数据规模与模板切分、超参、Loss 曲线、dev/test 指标、10 条随机 output 样例（含失败样例）、
已知局限（表内记忆 ≠ 推理；换模型/改端口后需重新生成数据）。

## 6. 目录与产物约定（建议）

```text
data/sft/                      # 小数据，可提交
  facts.json                   # 生成时的注册表快照 + commit hash
  faq_train.jsonl  faq_dev.jsonl  faq_test.jsonl
scripts/sft/
  make_dataset.py              # 生成数据（待实现）
  train_sft.py                 # 全参 SFT（待实现）
  eval_sft.py                  # greedy 评测（待实现）
outputs/sft-vllm-faq/          # 训练产物（不进 git；可放 /models 或 outputs/）
notes/SFT_TASK.md              # 本文件
```

服务化（可选后续）：把合并后的权重放到 `/models/sft-vllm-faq`，临时起一个 vLLM 实例（端口避开 8001-8003，比如 8011）
用 `curl` 冒烟；或注册进 `server/model_registry.json`。**注意 16GB 显存一次只能放一组**，别和 0.8B+Nemotron 同起。

## 7. 与其他「训练类」任务的关系（可扩展路线）

| 任务 | 数据 | 目标 | 优先级（做完本 SFT 后） |
|---|---|---|---|
| **SFT-Lite（本任务）** | 注册表事实 + 模板 | JSON 格式 + 事实 | 现在 |
| SFT-知识（继续） | 用 `notes/EVAL_RESULTS.md` 里 9B 答错的题做 QA | 把 9B 的错误示范教给 0.8B | 中 |
| LoRA 多 adapter | 本任务数据 × 多个「领域」 | 演示 vLLM `--enable-lora` 热切换 | 中 |
| 蒸馏（9B→0.8B） | 9B 生成答案 | 让小模型学大模型的输出分布 | 低（显存互斥） |
| DPO / 偏好 | 难以小规模做出可靠偏好 | — | 暂不做 |

## 8. 风险与边界

1. **容量**：135M 模型可能只学到「模板→字段」而不会泛化到很绕的问法；评测要按模板分组看。
2. **评估泄漏**：模板不交只是最低要求；同一事实的多种问法如果语义完全等价，模型「答对」也可能只是记住字段映射——可接受，但要在报告里写明这是「领域事实的格式对齐」，不是推理评测。
3. **数据陈旧**：事实来自注册表快照；改端口/换模型后要重新生成数据并重训，否则模型输出的是旧事实。
4. **显存冲突**：训练时如果 9B 或双小模型在线，显存不够（16GB）。训练前先停模型实例或确认空闲；
   也不要与 vLLM 服务同进程。
5. **模板一致性**：训练编码与推理生成必须用**同一 tokenizer/chat template**（这里是 SmolLM2-Instruct 的模板），
   否则输出分布会怪。
