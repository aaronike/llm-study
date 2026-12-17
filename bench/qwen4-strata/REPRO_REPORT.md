# Qwen4-35B-A3B on Strata：本机复现报告

- 日期：2026-12-16
- 参考文章：[知乎 johnson 的回答](https://www.zhihu.com/question/2112127802585637610/answer/2112680579116298319)
- 本机：Intel Core i7-14700KF / 64 GB DDR5 / NVIDIA RTX 4070 Ti SUPER 16 GB / Windows 11
- 结论先行：**文章的核心方向复现了（Strata 确实明显快于同模型 llama.cpp，64K–128K 约 2.0–2.3×，1M 窗口可用），但文章的几个标志性数字在本机没有复现：1M 下 146 tok/s 而不是 69.8、MTP 在 1M 仍接受 78.5%、`kv-resident 65536` 只慢 8% 而不是 20–26 倍、llama.cpp 在 128K 没有出现 45.2 的“断崖”。**

## 1. 环境对比

| 项目 | 文章 | 本机 |
|---|---|---|
| CPU | AMD Ryzen 7 5700X，8C/16T | Intel Core i7-14700KF，20C/28T |
| 内存 | 32 GB DDR4-2666 | 64 GB DDR5，4×16 GB，配置频率 4200 MT/s（G.Skill F5-7200J3445G16G） |
| GPU | RTX 5080 16 GB，960 GB/s | RTX 4070 Ti SUPER 16 GB，约 672 GB/s |
| GPU 互联 | PCIe 3.0 x16 | PCIe 4.0 x16 |
| 系统/驱动 | Windows 10，NVIDIA 32.0.16.1062 | Windows 11 10.0.26200，驱动 621.47，CUDA UMD 13.5 |
| 引擎 | Strata v0.2.28，CUDA 13 | Strata v0.2.28（Terminal/Control 0.1.76），engine `strata-q4-lite` 0.1.76，CUDA 13 构建 |
| 模型 | Abiray Qwen4-35B-A3B-Uncensored IQ3_M | 同一文件 |

这张表决定了不能把所有数字差异都归因于引擎：

- 本机 GPU 显存带宽约为 5080 的 70%，纯 GPU 带宽受限的短上下文解码应比文章慢；
- 本机 CPU 核心数、内存容量/类型和 PCIe 代数都高于文章，prefill 和长上下文的 CPU/内存部分应比文章快；
- **64 GB 对 32 GB 不是小差别**：1M 窗口时 Strata 仅 K/V 就要在 pinned RAM 中占用 10.31 GiB，另有约 13.06 GiB 专家池需要加载进 RAM，再加上 PLE 表和 trunk 页缓存，32 GB 机器没有余量，64 GB 可以容纳。这很可能是本机 1M 测试明显快于文章的主要原因（本次没有做 32 GB 限流对照实验）。

## 2. 实际搭建出来的文件与版本

按文章流程构建（全部使用 0.2.28 发布包里的官方工具）：

| 组件 | 文件 | 字节 | GiB |
|---|---|---:|---:|
| Trunk | `trunk40.gguf`（`qwen4_split_gguf.py` 生成） | 15,662,599,296 | 14.587 |
| Expert pack | `experts.bin` + `dense.bin`（`iq_pack.py --compat-bf16 --experts-bin`） | 14,019,461,120 + 809,718,272 | 13.057 + 0.754 |
| PLE | Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | 10.729 |
| MTP | `mtp-rt/`（官方 Qwen4 BF16 MTP 张量构建） | 924,746,657 | 0.861 |
| **合计** | | **42,936,783,585** | **39.988** |

- 39.988 GiB = 42.937 GB。文章表格的 40.02 实际是 **GiB**，不是 GB（差异在单位）。
- **更正我在上一条解读中的一个猜测**：这里不存在“PLE 被重复计数”。`trunk40.gguf` 本身包含 40 层的专家权重（`qwen4_split_gguf.py` 保留专家张量），再使用 `--experts-bin` 会额外写出独立的 `experts.bin`，这 13.06 GiB 是额外副本，所以磁盘占用确实约 40 GiB。只用官方默认路径不带 `--experts-bin` 时磁盘占用会更小（本次没有对比其性能）。
- 输入文件：Abiray `Qwen4-35B-A3B-Uncensored-abliterated-i1-IQ3_M.gguf`（27,669,643,360 字节，25.77 GiB，SHA-256 `0b165175fdf791754b7b7ffa37c001812a4a4150b6a66958857a65d04ffc7ca0`）；PLE 分片 SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`。
- MTP runtime 由 Qwen/Qwen4-35B-A3B 官方 BF16 MTP 张量（revision `849378c8db0d4537b7c6731738147378729d8920`）按 Strata 的 BF16 路线生成；文章同样给了约 0.88 GB 的 `mtp-rt`。该 runtime 是否与文章那 5 个文件逐字节相同无法验证。

引擎实际参数：

```text
--pack <pack> --native <trunk40.gguf> --native-dense-gguf <trunk40.gguf>
--ple-gguf <PLE shard2> --expert-profile expert-profile-40x256.bin
--expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv int8
--spec 2 --max-context <ctx> --kv-resident 32768 --conversation-cache-mib 0
```

`serve/server.py` 额外加了 `--mtp <mtp-rt> --spec 2 --spec-min-p 0.5`，并把 VRAM reserve 从 512 MiB 提升到了 1280 MiB（Windows 检测到显示占用时自动提升），引擎同时保留 8 GiB RAM 给系统。文章命令中使用的是 `--vision`；本次只测文本，未加载视觉模块。`--conversation-cache-mib 0` 是本次为了消除会话缓存影响显式关闭的，文章未说明该项。

启动方式：因为本次运行环境的沙箱最初限制了对安装目录 ACL 的修改和跨进程管道，实际采用 0.2.28 包内的 `serve/server.py --engine strata --config <run-config>` 直接启动同一 `strata.exe` 引擎；对普通用户应优先用官方 app / `strata launch` / `strata serve`。

## 3. 复现结果

### 3.1 Strata 全量结果（无审核 IQ3_M，单请求，`--parallel 1`）

测试协议：`thinking/effort=off`，`temperature=0.7`，`top_p=0.9`，大多数 case 生成上限 256 token；每个 case 的 prompt 用唯一前缀避免前缀缓存。prompt 是合成的英文技术填充文本，不是文章原始 prompt，因此 MTP 接受率不是严格同分布比较。`prompt` 为实际进入引擎的 token 数。

| 窗口 | case | prompt | 生成 | prefill tok/s | decode tok/s | MTP 接受 | 专家缓存命中 | K/V 显存命中 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 64K | `64k_short` | 85 | 256 | 380.7 | 147.9 | 87/121 (71.9%) | 93.7% | 99.45% |
| 64K | `64k_1604` | 1602 | 256 | 3024.9 | 163.6 | 98/127 (77.2%) | 97.4% | 99.63% |
| 64K | `64k_10500` | 10490 | 256 | 4407.9 | 171.5 | 101/119 (84.9%) | 98.6% | 98.33% |
| 64K | `64k_14500` | 14487 | 256 | 4508.0 | 170.2 | 98/122 (80.3%) | 99.0% | 98.01% |
| 64K | `64k_63000` | 62945 | 256 | 4743.2 | 154.4 | 89/113 (78.8%) | 99.0% | 94.26% |
| 128K | `128k_short` | 85 | 158 | 396.6 | 137.2 | 50/71 (70.4%) | 92.2% | 99.18% |
| 128K | `128k_21700` | 21681 | 256 | 4491.9 | 164.4 | 102/123 (82.9%) | 96.9% | 97.53% |
| 128K | `128k_28900` | 28874 | 256 | 4558.8 | 157.9 | 93/127 (73.2%) | 98.5% | 96.76% |
| 128K | `128k_120000` | 119895 | 256 | 4511.3 | 155.9 | 99/118 (83.9%) | 98.7% | 92.22% |
| 256K | `256k_short` | 88 | 240 | 308.2 | 149.4 | 83/104 (79.8%) | 93.3% | 99.40% |
| 256K | `256k_43800` | 43761 | 256 | 4545.8 | 155.4 | 93/119 (78.2%) | 97.5% | 95.35% |
| 512K | `512k_short` | 87 | 208 | 311.9 | 139.7 | 68/90 (75.6%) | 92.2% | 99.34% |
| 512K | `512k_87600_first` | 87523 | 256 | 4377.5 | 148.1 | 90/113 (79.6%) | 97.3% | 93.30% |
| 512K | `512k_87600_second` | 87523 | 256 | 4425.8 | 160.3 | 99/128 (77.3%) | 98.5% | 93.10% |
| 1M | `1m_short` | 86 | 212 | 269.1 | 147.5 | 75/91 (82.4%) | 93.4% | 99.33% |
| 1M | `1m_174700` | 174547 | 256 | 4024.8 | 146.0 | 95/121 (78.5%) | 96.8% | 89.91% |
| 1M + `kv-resident 65536` | `1m_kvres64k_short` | 91 | 240 | 281.8 | 139.1 | 76/106 (71.7%) | 93.3% | 99.42% |
| 1M + `kv-resident 65536` | `1m_kvres64k_174700` | 174548 | 256 | 3968.2 | 133.9 | 87/111 (78.4%) | 96.5% | 91.03% |

### 3.2 与文章关键行对照

文章的数字混合了 IQ3_XXS（177 那组）和 IQ3_M（150 那组）且硬件、prompt、采样均不同；下表只做量级对照，不是逐条件复刻。

| 场景 | 文章 | 本机复现 | 说明 |
|---|---:|---:|---|
| 64K，1604-token prompt，Strata | 202.4 | 163.6 | 本机 GPU 带宽约为 5080 的 70%，decode 偏低符合预期 |
| 64K，10.5K prompt，Strata | 126.8–171.4 | 171.5 | MTP 接受率 84.9%（文章该行 2–66%） |
| 64K，14.5K prompt，Strata | 147.8 | 170.2 | 本机 MTP 接受率更高（80.3% vs 16%） |
| 128K，21.7K prompt，Strata | 158.5 | 164.4 | 接近 |
| 128K，28.9K prompt，Strata | 141.9–183.5 | 157.9 | 在范围内 |
| 256K，43.8K prompt，Strata | 150.3 | 155.4 | 接近 |
| 512K，87.6K prompt，Strata 热/冷 | 179.0 / 55.6 | 160.3 / 148.1 | 本机两次都无冷启动崩塌；不是真正的冷缓存实验，见局限 |
| 1M，174.7K prompt，Strata | 69.8，MTP 0/0 | **146.0，MTP 95/121（78.5%）** | 文章 32 GB，本机 64 GB；MTP 在本机 1M 工作正常 |
| 1M，174.7K prompt，prefill | 1,977 tok/s（文中另称 46 s） | 4,024.8 tok/s（43.4 s） | 本机 CPU/PCIe 更快；文章表格与“46 s”本身不一致 |
| 1M + `kv-resident 65536`，174.7K prompt | decode 5.8，prefill 121；称 26×/20× 变慢 | **decode 133.9（−8%），prefill 3,968.2** | 未复现崩塌，机理见 3.4 |
| 64K，llama.cpp | 72.8 | 75.1–75.5（63K prompt 时 73.5） | 几乎完全一致 |
| 128K，llama.cpp | 45.2（断崖） | 74.3–74.4（21.7K/28.9K），71.2（120K） | 本机无断崖 |

### 3.3 同一模型、同一机器的 Strata vs llama.cpp

llama.cpp 使用 `llama-server` build b13360（1.1.1-dev，CUDA 13.5），同一 Abiray IQ3_M 文件，配置 `-ngl 99 --n-cpu-moe 10 -fa on -ctk q8_0 -ctv q8_0 --reasoning off -np 1`，MTP 关闭。该配置在 64K 的输出为 75.1–75.5 tok/s，正好落在文章的 72.8 附近。

| 窗口 | case | Strata decode | llama.cpp decode | 倍率 |
|---|---|---:|---:|---:|
| 64K | short | 147.9 | 75.1 | 1.97× |
| 64K | 1604 | 163.6 | 75.3 | 2.17× |
| 64K | 10.5K | 171.5 | 75.5 | 2.27× |
| 64K | 14.5K | 170.2 | 75.4 | 2.26× |
| 64K | 63K | 154.4 | 73.5 | 2.10× |
| 128K | short | 137.2 | 74.3 | 1.85× |
| 128K | 21.7K | 164.4 | 74.3 | 2.21× |
| 128K | 28.9K | 157.9 | 74.4 | 2.12× |
| 128K | 120K | 155.9 | 71.2 | 2.19× |

- 在本机上，**同模型 Strata / llama.cpp 的 decode 倍率约 2.0–2.3×**，与文章标题的 2.4× 同量级；文章 2.4× = 177/72.8 混用了 IQ3_XXS 的 Strata 与 IQ3_XXS 的 llama.cpp 基线，而本表两台引擎使用同一个无审核 IQ3_M。
- llama.cpp 的 prefill 约 1.0–1.4K tok/s，Strata 约 3.0–4.7K tok/s；本机 CPU 更强，但 Strata 的 prefill 仍有约 3× 优势。
- **128K 断崖没有复现**：llama.cpp 在 128K 窗口下从 21.7K 到 120K 实际 prompt，decode 只从 74.3 降到 71.2；文章声称的 72.8 → 45.2 在本机 64 GB 环境不存在。由于本机 GPU 带宽更低还测不出断崖，这更像是文章 32 GB 内存/配置导致的现象，而不是引擎固有特性。

### 3.4 1M 上下文与 `kv-resident` 账本

引擎启动日志（`logs/engine-*.log`）给出的 K/V 与专家缓存：

| 最大上下文 | 每层 QSA 常驻 VRAM cells | 完整 K/V 在 pinned RAM | 显存内专家槽 | 启动后剩余 VRAM |
|---|---:|---:|---:|---:|
| 64K | 32768 | 0.64 GiB | 7182 | 1622 MiB |
| 128K | 32768 | 1.29 GiB | 7063 | 1540 MiB |
| 256K | 32768 | 2.58 GiB | 6975 | 1499 MiB |
| 512K | 32768 | 5.16 GiB | 6673 | 1519 MiB |
| 1M | 32768 | 10.31 GiB | 6080 | 1445 MiB |
| 1M + `kv-resident 65536` | 65536 | 10.31 GiB | 5784 | 1500 MiB |

- Qwen4 只有 10 层 QSA 维护 K/V cache；引擎日志明确显示“32768 of 1048576 cells per QSA layer”，不是 40 层都存 KV。`kv-resident` 从 32768 提高到 65536，只是每 QSA 层 VRAM 常驻从 32768 个 cell 增到 65536 个 cell，约多 0.32 GiB VRAM；专家槽从 6080 降到 5784（7.75 → 7.38 GiB）。这直接解释了实测只慢约 8%，而不是文章声称的 VRAM 被 KV 吃满 15.1/16 GB。
- 在 1M、`kv-resident 65536` 下，启动后仍有约 1.5 GiB VRAM 空余；预填充时 `nvidia-smi` 显示 GPU 利用率约 99%，不是文章所说的 4%。
- 运行中 K/V stream 的 VRAM 命中率：64K 档约 94–99.6%，1M 174.7K prompt 为 89.9%，1M+65536 为 91.0%；与文章量级一致。

**完整 1M 输入加成测试**（本机 64 GB，`--max-context 1048576`）：

真正构造了一个 **1,039,094 token** 的 prompt（距 1,048,576 上限仅约 9K）：

| 指标 | 结果 |
|---|---:|
| prompt token | 1,039,094 |
| prefill | 2,265.4 tok/s，458.7 s（约 7.6 分钟） |
| decode（生成 64 token） | 84.6 tok/s |
| MTP 接受 | 24/29（82.8%） |
| 专家缓存命中 | 86.9% |
| K/V 显存命中 | 82.52%，264 MiB 从 RAM 读 |
| 结果 | 完成，未崩溃 |

这说明：**1M 窗口确实能完整填满并跑完**，但在本机也不是“prefill 46 秒能搞定”的负载。文章里的 46 秒若是 174.7K prompt 的测量（我们测到 43.4 秒），还算自洽；若是完整的 1M token prefill，则与其自己表中的 1,977 tok/s 和本机实测都矛盾。

## 4. 与文章不一致的地方（重点）

1. **1M 速度与 MTP**：文章 174.7K prompt / 1M 窗口为 69.8 tok/s、MTP 0/0；本机同条件为 146.0 tok/s、MTP 78.5%。完整 1M prompt 也能跑，decode 84.6。文章“1M 时 draft 层读不完 10.31 GiB KV”的说法不是普遍机制——至少在 64 GB RAM + 0.1.76 引擎上不成立。更可能的原因是文章那台 32 GB 机器的内存压力（10.31 GiB pinned K/V + 13.06 GiB 专家池 + PLE/trunk）或他们特定配置。
2. **`kv-resident 65536` 负优化**：文章说 KV 占满 15.1/16 GB、GPU 利用率掉到 4%、decode 150 → 5.8；本机只从 146.0 降到 133.9（−8%），专家槽从 6080 降到 5784，显存总占用 15.29 GB（这是整个引擎/模型/显示占用，不是 KV 本身）。文章把总 VRAM 占用或某个其他 buffer 归因成了 K/V。建议仍保持 32768，但不要相信 20–26× 的惩罚。
3. **llama.cpp 的 128K 断崖**：本机 llama.cpp 128K 下 74.3–74.4 tok/s，120K prompt 时也还有 71.2；文章 72.8 → 45.2 未复现。由于本机 GPU 更慢、CPU/内存更强，很难把这一差异归到 GPU 上；32 GB 内存或文章当时的 q8_0/上下文参数更可能是主因。
4. **“1M prefill 46 秒”**：本机 174.7K prompt prefill 43.4 s，但完整 1M token prompt 需要 458.7 s。文章表格又写 174.7K 时 1,977 tok/s（对应约 88 s）。三个数字互相不一致；应把它当作口径不明的宣传数字。
5. **KV 理论账**：文章第 10 节用“40 层 × 64K × 2 KB = 6.5 GB”估算 64K KV，但 Qwen4 只有 10 层 QSA 存 KV；引擎日志给 64K 完整 K/V = 0.64 GiB、1M = 10.31 GiB。它自己的表（0.64 GiB @64K、10.31 GiB @1M）才是对的。基于 6.5 GB 算出的“理论上限 119 tok/s”也不应使用。
6. **文件大小单位**：复现出的 40 GiB 级 pack 说明文章表格中的“GB”其实是 GiB；总量计算本身没有错，但不要与以 GB 标称的显存/磁盘预算直接比较。
7. **MTP 接受率**：文章短上下文 72–78% 与我们接近（我们 70–85%）；但文章长上下文/1M 的低接受率没有复现。MTP 接受率对输出内容、采样参数和内存压力很敏感，不能脱离 prompt 比较。

### 已经复现的部分

- Strata 0.2.28 的安装、split/pack、`mtp-rt`、40×256 expert profile 全流程可复现；文件总量与文章基本一致。
- 同机同模型下 Strata 比 llama.cpp 快约 2.0–2.3×，与文章“约 2.4×”同量级。
- 64K–256K 的 Strata decode 为约 155–172 tok/s（中等长度 prompt）；更短的 85-token prompt 为 137–149 tok/s（样本短、受预热影响）。这些数字和文章相应区间基本一致；llama.cpp 64K 为 75 tok/s，和文章 72.8 几乎相同。
- 1M 上下文不是崩溃；在 64 GB 机器上可以完整填满并跑完（84.6 tok/s decode），带 174.7K prompt 为 146 tok/s。
- 32768 的 `kv-resident` 是安全选择；65536 只在本机带来个位数百分比损失，但仍不推荐作为日常设置。

## 5. 局限

- **不是同一台机器**：GPU 带宽比文章低约 30%，CPU/RAM/PCIe 比文章高；因此本机的短上下文 decode 比文章低、prefill 比文章高是符合预期的。
- 1M/长上下文结果受 64 GB 内存影响很大；没有模拟 32 GB 环境（例如限制引擎 RAM），所以不能逐数字复刻文章 32 GB 下的 1M 表现。
- 合成 prompt 不是文章原 prompt；重复填充文本可能提高 MTP 接受率，单次结果无方差统计。
- `llama.cpp` 只测了 64K/128K 两档，`ncmoe=10` 沿用文章调优，未在本机重新扫 ncmoe/线程数；只测了 MTP 关闭；未测 192K/256K 等更高 llama.cpp 窗口。
- 未做 32 GB 限流、未测视觉（`--vision` 关闭）、未测官方 IQ3_XXS 的 Strata 177 行、未做质量/准确率评测。
- 文章没有写明 `strata-q4-lite` 引擎的子版本；本次使用 v0.2.28 包内的 0.1.76。若文章实际用的是 0.1.75.x，1M 或 `kv-resident` 行为也可能存在版本差异。
- DSH 环境把 GPU 显示预留从 512 MiB 提升到了 1280 MiB，另有桌面程序占用约 1.2–1.8 GiB 显存；专家的显存缓存位比“干净机器 + 512 MiB reserve”少，对 Strata decode 是偏保守的。
- 测试使用的是未审核 3-bit 模型，只测了速度；输出质量、拒答率和安全性不在复现范围内。

## 6. 复现入口与原始数据

- 主套件（18 个 case，64K–1M）：`results/runs/qwen4-strata-64g-20261216/`，逐配置 JSON 与 `summary.json`。
- 1M 满载 prompt：`results/runs/qwen4-strata-1m-full-20261216/1m-full.json`。
- llama.cpp 64K/128K：`results/llama/llama-64k.json`、`results/llama/llama-128k.json`。
- 运行配置：`results/configs/qwen4-uncensored-iq3_m-*.json`。
- 引擎日志：`logs/engine-65536.log`、`engine-131072.log`、`engine-262144.log`、`engine-524288.log`、`engine-1048576.log`、`engine-1048576-kvres65536.log`、`engine-1048576-full.log`；llama 日志 `logs/llama-64k.out`、`logs/llama-128k.out`。
- 辅助脚本：`scripts/fetch_hf.py`（断点续传下载）、`scripts/bench_client.py`（HTTP 请求与引擎日志解析）、`scripts/run_suite.py`（按 plan 启停 Strata 服务并跑套件）；`scripts/pylib` 中安装了 `tokenizers 1.0.0`，仅用于离线估算 prompt token 数。
- 复跑：
  ```powershell
  python scripts\run_suite.py --plan results\suite-plan.json
  # 完整 1M
  python scripts\run_suite.py --plan results\suite-plan-1m-full.json
  # llama.cpp 64K（在 llama 服务已手动启动、监听 18081 的情况下）
  python scripts\bench_client.py --base-url http://127.0.0.1:18081 `
    --model qwen4-35b-a3b-iq3-m-uncensored --cases results\cases-64k.json `
    --out results\llama\llama-64k.json --timeout 3600 --run-id llama-64k
  ```

启动 llama.cpp 的完整参数（64K；128K 只需把 `-c 65536` 改为 `-c 131072`，输出路径改 128K）：

```powershell
.\llama\b13360\llama-server.exe -m .\models\abiray\Qwen4-35B-A3B-Uncensored-i1-IQ3_M.gguf `
  --host 127.0.0.1 --port 18081 -c 65536 -ngl 99 --n-cpu-moe 10 `
  -fa on -ctk q8_0 -ctv q8_0 --reasoning off -np 1 `
  --alias qwen4-35b-a3b-iq3-m-uncensored
```

Strata 本次使用 0.2.28 发布包：Terminal/Control 0.1.76 与 `strata-q4-lite` 0.1.76 CUDA 13 引擎；llama.cpp 使用 release b13360（1.1.1-dev，commit `ef7927ca1`）CUDA 13.5 Windows 构建。

## 7. 核心文件哈希

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| Abiray IQ3_M GGUF | 27,669,643,360 | `0b165175fdf791754b7b7ffa37c001812a4a4150b6a66958857a65d04ffc7ca0` |
| Unsloth PLE shard2 | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
