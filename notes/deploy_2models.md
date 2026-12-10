# 双模型部署与评测简报：Qwen3.5-0.8B + Nemotron-3.5-Bolt-E2B (BF16)

- 日期：2026-12-10（Asia/Shanghai）
- 硬件：RTX 4070 Ti SUPER 16GB（Ada sm_89，16376 MiB 可用），WSL2 Ubuntu 24.04，vLLM **0.35.0**
- 执行者：agent `deploy-eval-2models`（只动 :8001 的 9B 实例；:8000/:8010/:8080 未触碰）

## TL;DR

| 项目 | 结果 |
|---|---|
| 下载 | 两个模型均经 `hf-mirror` 下载完成：`/models/Qwen3.5-0.8B`（1.7G）、`/models/Nemotron-3.5-Bolt-E2B-BF16`（9.7G） |
| 同时部署 | ✅ **同时运行**：`:8002` Qwen3.5-0.8B（BF16）、`:8003` Nemotron-3.5-Bolt-E2B（BF16），`max-model-len` 均 4096 |
| 显存 | 双实例合计 **≈15.9 GiB / 16.4 GiB（约 97%）**，余量 ≈ 420–470 MiB；全程无 OOM |
| 冒烟 | 两个端点 `POST /v1/chat/completions` 均 200；Qwen 带 `enable_thinking:false` 生效，Nemotron 该字段无害 |
| 评测 | C-Eval 100、MMLU-Pro 100 各 2 个模型全部跑完（native runner，0-shot，thinking=off） |
| BF16 vs GGUF | **BF16 一次成功，未启用 GGUF Q4_K_M 兜底**（无需降级） |
| 9B | 已按指示停掉（`:8001` 空闲、未重启）；原启动参数已记录在 `wsl-setup/tmp-restore-9b.sh` |

## 1) 下载

```bash
export HF_ENDPOINT=https://hf-mirror.com
/opt/venv/bin/hf download Qwen/Qwen3.5-0.8B                  --local-dir /models/Qwen3.5-0.8B                  --max-workers 4
/opt/venv/bin/hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 --local-dir /models/Nemotron-3.5-Bolt-E2B-BF16 --max-workers 4
```

| 模型 | 文件数 | 主权重 | 目录大小 | 下载耗时 | 备注 |
|---|---:|---:|---:|---:|---|
| Qwen/Qwen3.5-0.8B | 13 | `model.safetensors-00001-of-00001.safetensors` 1,746,942,600 B | 1.7G | ≈25 s | 顺利 |
| nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 | 18 | `model-00001-of-00001.safetensors` 10,208,869,044 B | 9.7G | ≈127 s | 中途遇到一次 429（限流），hf 客户端自动 retry 25 s 后成功 |

- `/models` 盘：1007G 总，使用 47G，剩余 910G。
- 下载日志：`/models/.dl/qwen08.log`、`/models/.dl/nemotron.log`。
- 两份 README 均已在本地（用于解析官方分），未额外下载 GGUF 仓库。

## 2) 显存规划与部署

### 2.1 先停 9B（已记录原启动参数）

停之前从 `/proc/5207/cmdline` 抄下原命令，保存为可执行恢复脚本 `wsl-setup/tmp-restore-9b.sh`（pid 写回 `/root/vllm-qwen.pid`）。原参数：

```
vllm serve /models/Qwen3.5-9B --served-model-name qwen3.5-9b --host 0.0.0.0 --port 8001
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4
  --gpu-memory-utilization 0.90 --quantization fp8_per_tensor --trust-remote-code
  --disable-log-requests --kv-cache-memory=1200000000
  -cc '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}'
```

`kill $(cat /root/vllm-qwen.pid)` 后 **4 s 退出**，`:8001` 释放；显存 **14234 → 1561 MiB**（桌面/Xwayland 基线），为两个新实例腾出 ≈14.2 GiB。

### 2.2 两个实例（同时启动，均一次成功，未降级）

**Qwen3.5-0.8B → :8002**

```bash
/opt/venv/bin/vllm serve /models/Qwen3.5-0.8B --served-model-name qwen3.5-0.8b \
  --host 0.0.0.0 --port 8002 --max-model-len 4096 --max-num-seqs 4 \
  --gpu-memory-utilization 0.18 --kv-cache-memory=600000000 \
  --trust-remote-code --disable-log-requests
```

**Nemotron-3.5-Bolt-E2B-BF16 → :8003**（架构 `Gemma4ForConditionalGeneration`，含 vision/audio tower）

```bash
/opt/venv/bin/vllm serve /models/Nemotron-3.5-Bolt-E2B-BF16 --served-model-name nemotron-3.5-bolt-e2b \
  --host 0.0.0.0 --port 8003 --max-model-len 4096 \
  --gpu-memory-utilization 0.62 --kv-cache-memory=1000000000 \
  --trust-remote-code --disable-log-requests
```

| 指标 | :8002 Qwen3.5-0.8B | :8003 Nemotron-3.5-Bolt-E2B |
|---|---|---|
| `/v1/models` id | `qwen3.5-0.8b` | `nemotron-3.5-bolt-e2b` |
| max_model_len | 4096 | 4096 |
| 启动耗时（进程起→可服务） | **≈155 s**（12:07:57 → 12:10:29-34） | **≈140 s**（12:10:22 → 12:12:42） |
| 权重加载 | 1.63 GiB / 1.67 s | 9.75 GiB / 6.87 s |
| 主要启动开销 | Qwen GDN Triton warmup + CUDA graph capture（12:10:21 起） | inductor 编译 compile range(1,2048) **23.97 s** + CUDA graph capture |
| KV cache（`--kv-cache-memory`） | 20,239 tokens / 0.56 GiB，4096 ctx 并发 4.94x | 53,143 tokens / 0.93 GiB，4096 ctx 并发 12.97x |
| 显存占用（增量法估算） | **≈2.7 GiB** | **≈11.6 GiB** |
| 进程 | pid 8514（EngineCore 8675），log `/models/.run/vllm-qwen08.log` | pid 9217（EngineCore 9499），log `/models/.run/vllm-nemotron.log` |

### 2.3 同时部署的显存边界（重要结论）

- 实测总占用：**15,886–15,956 MiB / 16,376 MiB（≈97%）**，余量仅 **≈420–470 MiB**；稳定运行（含 4 轮 100 题评测）无 OOM。
- 增量测量：基线 1,561 → 只跑 0.8B 4,308（+2,747）→ 两个都跑 15,922（Nemotron +11,614 MiB）。
- **`--kv-cache-memory` 与 `--gpu-memory-utilization` 同时给时，gpu-memory-utilization 实际被绕过**：两个实例日志都打印 `reserved ... memory for KV Cache as specified by kv_cache_memory_bytes config and skipped memory profiling. This does not respect the gpu_memory_utilization config`。所以 0.18+0.62=0.80 的"预算和"并不是约束，真正吃显存的是**权重 + 多模态 encoder + 大量 CUDA graph**（Nemotron 的 graph capture 上限到 512 token，额外开销大）。
- 结论：**16GB 卡能同时放下 0.8B BF16 + Nemotron E2B BF16（4096 ctx），但已到边**；再加 9B（14.3GB）绝无可能。若后续要抬 ctx / max-num-seqs，优先调小 `--max-model-len` 或禁用 graph（`--enforce-eager`），不要指望调低 utilization。

## 3) 冒烟验证（两个端口都 200）

请求体（Qwen 用 `chat_template_kwargs.enable_thinking=false`；Nemotron 同样字段，未报错）：

```json
{"model":"<served-name>","messages":[{"role":"user","content":"你好，请用一句话介绍你自己。"}],
 "max_tokens":32,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}
```

| 端口 | 结果 | 首包延迟 | 返回内容（节选） |
|---|---|---|---|
| :8002 | 200 OK，`finish_reason=length`，usage 19+32 tok | 444 ms | "你好！我是 Qwen3.5，由通义实验室自主研发的超大规模语言模型，能够处理复杂逻辑、多语言及代码生成等任务" |
| :8003 | 200 OK，`finish_reason=stop`，usage 18+15 tok | 2192 ms（首次，含 Triton JIT） | "我是一个由 Google DeepMind 开发的开放权重大型语言模型。" |

- `reasoning` 字段两个都为空 → 非思考模式生效。
- 预热后短回复吞吐：8002 ≈ **219 tok/s**（169 ms / 37 tok），8003 ≈ **105 tok/s**（325 ms / 34 tok）。
- 另：0.8B 的首个请求前日志有 `Triton kernel JIT compilation during inference` 提示，属一次性延迟尖峰，不影响评测。

## 4) 评测

评测后端 `:8010`（未改动），native runner（直接 `/v1/chat/completions` + 自写判分，**0-shot、temperature=0**），每模型每任务 `limit=100`，`thinking=false`：

```json
{"task":"ceval-valid","limit":100,"thinking":false,"runner":"native","batch_size":4,
 "model_base":"http://127.0.0.1:8002/v1"}
```

> 注：eval_server 同一时间只允许 1 个 run（并发提交会 409），因此 4 个 run 是**顺序**跑的。

### 4.1 结果

| 模型 | 端口 | 任务 | 样本 | 分数 | 官方分 | 差值 | run 耗时 | run_id |
|---|---|---|---:|---:|---:|---:|---:|---|
| Qwen3.5-0.8B | 8002 | C-Eval | 100 | **43.0%** | 46.4 | **−3.4** | 80.8 s | `20261210_121133_6d55` |
| Qwen3.5-0.8B | 8002 | MMLU-Pro | 100 | **15.0%** | 29.7 | **−14.7** | 18.1 s | `20261210_121324_e8ae` |
| Nemotron-3.5-Bolt-E2B | 8003 | C-Eval | 100 | **45.0%** | N/A（未发布） | — | 40.8 s | `20261210_121351_2cff` |
| Nemotron-3.5-Bolt-E2B | 8003 | MMLU-Pro | 100 | **37.0%** | N/A（未发布） | — | 10.0 s | `20261210_121437_b492` |

- C-Eval 的 run 耗时包含首次加载 ceval-exam 多个学科 configs（约 25–65 s）；实际逐题生成很快（0.8B 100 题约 14 s，Nemotron 约 6–10 s）。
- 结果原件：`wsl-setup/eval_runs/<run_id>.json` 与 `eval_runs/<run_id>.log`；汇总副本在 `/models/.run/eval-*.json`。

### 4.2 官方口径与差值口径（务必注意）

- **eval_server 的 official 目录来自 `official_scores.json`，那是 Qwen3.5-9B 的官方分**（C-Eval 88.2 / MMLU-Pro 82.5）。因此两个新模型的 run 里 `result_rows[].official_score/delta` 仍然是"对 9B 官方分"算的，**不可用**。上表差值是按各自 model card 手算的。
- Qwen3.5-0.8B 官方分（model card `Benchmark Results → Language` 表，Non-Thinking Mode 行）：
  - **C-Eval 46.4、MMLU-Pro 29.7**（Thinking 行分别是 50.5 / 42.3，未采用）。
  - 官方口径：表下注 `top_p=0.95, top_k=20, presence_penalty=1.5, temperature=1.0`；**few-shot 数与提示词未披露**（Qwen 内部评测栈）。本地复现是 0-shot 贪心，所以 C-Eval 只差 −3.4 分，MMLU-Pro 差 −14.7 分，方向合理。
  - MMLU-Pro 低分还可能被 245 token 输出上限（native 默认 `min(256, ctx*0.06)`）与 10 选 1 格式影响。**已用原始 prompt 抽查 8 题**：0.8B 在非思考 0-shot 下本身就大量直接输出 "A"（不是抽取失败），属模型能力/协议差异，非评测 harness bug。
- Nemotron-3.5-Bolt-E2B 官方分：
  - 其 model card `Benchmarks` 表**没有发布 C-Eval / MMLU-Pro**（BF16 与 Q4_K_M 两版 README 均核对过；base 模型 `google/gemma-4-E2B-it` 的 card 也没有这两个分），故两项官方分记为 **null / N/A**，不给差值。
  - 官方表是 MultiChallenge、RoleBench、RoleMRC、EQ-Bench v3、Brevity、BFCL-v3、ToolSandbox、Tau2-Bench、IFBench、RULER(64K)、LongBench v2(48K) 等英文 agent/指令/长文任务；除 RoleBench Custom、EQ-Bench v3、RULER(64K) 外均为 reasoning（thinking）模式。
  - 本机 C-Eval 45.0 说明其中文知识并非零，但与官方无可比数据。
- 机器可读的官方分已写入 **`wsl-setup/official_scores_extra.json`**：

```json
{"Qwen3.5-0.8B": {"C-Eval": 46.4, "MMLU-Pro": 29.7},
 "Nemotron-3.5-Bolt-E2B": {"C-Eval": null, "MMLU-Pro": null},
 "_meta": { ...来源 URL / 官方口径 / notes，可忽略... }}
```

## 5) 当前状态与恢复

- **保持运行**（按要求未停）：`:8002` pid 8514、`:8003` pid 9217；pid 文件在 `/models/.run/vllm-qwen08.pid`、`/models/.run/vllm-nemotron.pid`。
- `:8001` Qwen3.5-9B **已停止、未重启**；lead 决定恢复时执行 `bash wsl-setup/tmp-restore-9b.sh`（原命令、pid 文件、日志路径均在里面；GPU 上两个新实例共占 15.9G，**恢复 9B 前必须先停掉这两个新实例**）。
- `:8000` 网关 / `:8010` 评测后端 / `:8080` 对话页均未被我触碰（期间网关进程被 lead 团队其他 agent 重启过，与我无关）。
- 备注：评测/探活期间还观察到有其他 agent 每 5 s 轮询 `/v1/models`，对服务无影响。

## 6) 遇到的问题与解决

| 问题 | 现象 | 处理 |
|---|---|---|
| hf-mirror 限流 | Nemotron 第 8 个文件 429 `Rate limited` | hf 客户端自动 retry 25 s 后成功；未换源 |
| 0.8B 首启像"卡住" | EngineCore 单线程 ~90% CPU、GPU 0%、日志 1.5 分钟无输出 | 实为 Qwen GDN Triton warmup + CUDA graph capture，继续等待即在 ≈155 s 内就绪；未启用降级参数 |
| 双实例显存很紧 | 15.9/16.4 GiB，余 450 MiB | 实测稳定；`--kv-cache-memory` 已把 KV 固定为 0.56/0.93 GiB，主要吃显存的是权重+CUDA graph；若加负载建议先 `--enforce-eager`/降 ctx |
| KV/显存参数不生效 | `gpu-memory-utilization` 被 `kv_cache_memory_bytes` 覆盖并跳过 profiling | 已知，记录在 §2.3；不是故障 |
| WSL 下 nvidia-smi 无法按进程计量 | `--query-compute-apps` 显存全 `N/A` | 用"启动增量法"估算各实例占用（基线→单实例→双实例） |
| eval_server tokenizer 推断 | 8002 的 `model.tokenizer` 被推断成 `Qwen/Qwen3.5-9B`（TOKENIZER_HINTS 前缀匹配），8003 为 null | 只影响 lm_eval completions 模式的 tokenizer，native runner 不用，未影响评测 |
| 官方分错配 | `result_rows.official_score` 仍是 9B 的 88.2/82.5 | 不用该字段，按 model card 手算差值并写入 `official_scores_extra.json` |

## 7) 复现用命令与临时文件

- 部署：`wsl-setup/tmp-serve-08b.sh`、`wsl-setup/tmp-serve-nemotron.sh`
- 停 9B / 恢复 9B：`wsl-setup/tmp-stop-9b.sh`、`wsl-setup/tmp-restore-9b.sh`
- 冒烟/压测：`wsl-setup/tmp-smoke.sh`、`wsl-setup/tmp-bench.sh`
- 评测：`wsl-setup/tmp-eval.sh`（提交 + 轮询）
- 模型目录：`/models/Qwen3.5-0.8B`、`/models/Nemotron-3.5-Bolt-E2B-BF16`（约束内新建）
- 官方分：`wsl-setup/official_scores_extra.json`

> 未修改 `gateway.py` / `model.html` / 其他页面 / `eval_server.py` / 任何现有 `.sh`。
