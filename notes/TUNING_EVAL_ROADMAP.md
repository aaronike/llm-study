# 调优 + 评测一体路线图（从 docs/tuning.html 附录 B 移出）

> 来源：`docs/tuning.html` 附录 B「调优 + 评测一体：路线图设计」· 移出日期 2026-12-18。
> 性质：项目计划（只设计未实现），不属于调优知识；页面保留 `#roadmap` 锚点指向本文件。
> 相关：`notes/PAGE_DYNAMICS_PLAN.md`（页面动效方案，仍未实施）。

## 附录 B｜调优 + 评测一体：路线图设计 ROADMAP · 只设计不实现 把 /study 的压测扩展成「配置矩阵自动评测 + 回归对比 + 报告生成」

   **一句话定义：**让「改一个 vLLM 参数 → 自动重启变体 → 跑固定压测矩阵 → 采集 /metrics 与硬件指标 → 统计对比 → 出报告」变成一个可重复、可回归、挡得住噪声的流水线，而不是每次手工点一次压测。

#### 现状（已核实）

```
gateway.py 已经具备最小实验骨架：
  POST /study/api/bench    → 启动压测作业，返回 {id}
  GET  /study/api/bench?id → 作业状态 / 进度 / result
  result 结构里已有：config、per_request[]（ttft/itl/e2e/tokens）、
                    ttft/itl/e2e 直方图聚合、output_tps、kv_peak、peak_running
  /study 页面每 2s 拉 /study/api/metrics（含 vLLM /metrics + nvidia-smi 解析）
不足：没有「配置」维度、没有重复/统计、没有冷启动隔离、没有报告与门禁。
```

#### 总体流程（五段）

        STEP 1
 定义矩阵
 实验 spec：变体（参数组合）× 负载（并发/长度）× 重复次数 × 验收阈值。单文件 JSON，可入 git。

        STEP 2
 自动起停
 runner 按变体重启 vLLM（独立端口 8101+、独立日志），轮询  /health  与  /v1/models  等就绪。

        STEP 3
 预热 + 压测
 先发 N 个 warmup 请求丢弃（编译/图/缓存预热），再按负载矩阵跑固定请求；全程采样 /metrics、nvidia-smi、日志。

        STEP 4
 采集 + 统计
 per-request 原始样本落 jsonl；聚合 median/p95/p99、吞吐、命中率、preemptions；重复 R 次算中位数与变异系数。

        STEP 5
 对比 + 报告
 与基线逐项 delta（%）+ 置信区间 + 门禁判定；生成暗色 HTML 报告 + 结论 + 环境指纹。

#### 数据结构建议（示例，不是最终 schema）

```
// 1) 实验定义 experiments/tuning-2026-12.json
{
  "id": "exp-kv-ctx-20261210",
  "base_cmd": ["vllm", "serve", "/models/SmolLM2-135M-Instruct",
               "--served-model-name", "smollm2-135m", "--port", "{PORT}",
               "--host", "127.0.0.1"],
  "variants": [
    {"name": "baseline", "args": ["--max-model-len","2048","--gpu-memory-utilization","0.30"]},
    {"name": "mem55",    "args": ["--max-model-len","2048","--gpu-memory-utilization","0.55"]},
    {"name": "mem55_ctx4k","args":["--max-model-len","4096","--gpu-memory-utilization","0.55"]},
    {"name": "interactive","args":["--max-model-len","2048","--gpu-memory-utilization","0.45",
                                   "--max-num-active-seqs","16","--performance-mode","interactivity"]}
  ],
  "workloads": [
    {"name": "latency",  "concurrency": 1,  "num_requests": 8,  "prompt_tokens": 128, "max_tokens": 128},
    {"name": "chat",     "concurrency": 4,  "num_requests": 24, "prompt_tokens": 512, "max_tokens": 128},
    {"name": "throughput","concurrency": 16,"num_requests": 64, "prompt_tokens": 1024,"max_tokens": 128}
  ],
  "repeats": 3,
  "warmup_requests": 8,
  "sampling": {"temperature": 0, "ignore_eos": true, "seed": 0},
  "acceptance": {                       // 回归门禁：相对 baseline
    "ttft_p95_ms_max_delta_pct":  10,   // 变差超过 10% 直接判不通过
    "itl_p95_ms_max_delta_pct":   10,
    "output_tps_min_delta_pct":  -5,    // 吞吐至少不能掉 5%
    "min_repeats_for_significance": 3
  }
}

// 2) 单次运行记录 results/exp-kv-ctx-20261210.jsonl（一行一个 run）
{
  "run_id": "exp-kv-ctx-20261210/mem55/chat/r1",
  "variant": "mem55", "workload": "chat", "repeat": 1,
  "env": {"vllm": "0.35.0", "torch": "2.14.0+cu130", "gpu": "RTX 4070 Ti SUPER",
          "driver": "621.47", "wsl_kernel": "5.15.167.4", "gpu_clock_mhz": 2610,
          "desktop_load_note": "game closed", "ts": "2026-12-10T10:00:00+08:00"},
  "engine": {"max_model_len": 2048, "gpu_memory_utilization": 0.55,
             "kv_cache_gib": 7.1, "kv_blocks": 5060, "max_concurrency": 161,
             "attention_backend": "FLASH_ATTN", "cudagraph_mode": "FULL_AND_PIECEWISE"},
  "metrics": {"ttft_ms": {"p50": 48.2, "p95": 71.5, "count": 24},
              "itl_ms":  {"p50": 6.9,  "p95": 9.1},
              "e2e_ms":  {"p50": 930,  "p95": 1050},
              "output_tps": 512.4, "request_rps": 4.1,
              "kv_peak_pct": 3.2, "prefix_hit_rate": 0.83, "preemptions": 0},
  "samples_file": "raw/mem55/chat/r1.jsonl",   // 每次请求一行，便于重算统计
  "logs": {"vllm": "logs/mem55.log", "digest": "sha256:..."}
}
```

#### 执行细节（决定数据可不可信的部分）

#### 必须做

- **单变量**：一个变体只改一组参数，否则无法归因。

- **冷启动隔离**：每个变体重新起进程（vLLM 启动约 53 s，其中 40 s 图捕获），避免「上一个变体的缓存」污染。

- **预热丢弃**：前 8~16 个请求丢弃（编译/图/缓存/频率爬坡）。

- **固定 workload 参数**：temperature=0、ignore_eos=true、固定 prompt 长度（用填充文本），避免随机长度造成方差。

- **记录环境指纹**：GPU 是否被游戏/桌面占用、时钟、驱动、WSL 内核；这些比参数更能解释异常。

- **重复 R≥3**：取中位数，并算变异系数（CV>5% 认为噪声大，需重跑）。

#### 常见坑

- 拿旧数据对比新数据：换了 vLLM 版本/驱动/显存预算后不可比。

- 只比平均值：p95 才是体验指标，平均会被长尾掩盖。

- prefix caching 没控制：同一 prompt 重复跑，第二次开始 TTFT 全被缓存吃掉 → 要明确记录或每次重启（天然冷缓存）。

- 多个变体并行跑：GPU 共享会让所有数字失真，必须串行。

- 只看吞吐：可能换来 p99 崩溃，门禁必须同时看 TTFT/ITL 的 p95。

#### 报告与门禁（输出产物）

```
report.html（暗色，风格与本页一致）
├─ 实验元信息：spec 哈希、vLLM/torch/驱动版本、开始时间、总耗时
├─ 结论卡片：每个变体 ✓/✗ + 一句话（如「mem55：吞吐 +37%，TTFT p95 +4%，通过」）
├─ 对比表：variant × workload × {TTFT p50/p95, ITL p95, e2e p95, output_tps, KV峰值}
│           每格显示 baseline 值 + delta% + 是否超过门禁
├─ 矩阵热力图：变体 × 负载（颜色=相对 baseline 的吞吐变化）
├─ 逐变体详情：启动日志摘要（backend、KV 块数、图捕获耗时）、异常/警告
└─ 附录：原始 jsonl 路径 + 复跑命令（一条命令即可复现）

门禁判定（建议默认）：
  · output_tps 相对 baseline 下降 > 5%          → 不通过
  · TTFT p95 或 ITL p95 相对 baseline 上升 > 10% → 不通过
  · 同一 run 的 repeats 间 CV > 5%              → 标记噪声大、需重跑
  · 所有指标都在阈值内                            → 通过，可写入「当前最优配置」
```

#### 接入方式（不改现有服务的前提下）

#### 推荐架构

- 独立  experiments/runner.py ：管理 vLLM 子进程（端口 8101+），不碰 :8000/:8001。

- 复用 gateway 的压测逻辑（把  run_one()  抽成库），或让 runner 直接调用 OpenAI 兼容接口做流式计时。

- 新增只读接口： GET /study/api/experiments （列表）、 GET /study/api/experiments/{id} （详情+报告链接），写文件到  wsl-setup/experiments/ 。

- 报告生成：读 jsonl → 纯静态 HTML（和本页一样内联 CSS/JS，无 CDN，便于  /study/tuning  风格统一）。

- 建议先做「手动触发 + 串行执行」，充分可信后再加 API/定时任务。

#### 成本估算（本机）

- 单变体：重启 ~60 s + warmup ~10 s + 3 个 workload × 3 repeats × 20~40 s ≈ 3~5 min。

- 6 个变体 ≈ 20~35 min；建议夜间/空闲跑，避免游戏与应用抢 GPU。

- 磁盘：每次实验的 raw jsonl + 日志 ≈ 几 MB~几十 MB（per-request 级别），可定期清理。

- 风险：runner 如果杀错进程会影响 :8001 —— 必须用独立端口与 PID 文件，绝不  pkill vllm 。

    **最小可行版本（MVP）建议顺序：**① 手动改 04-serve.sh 重启 + /study 压测（现在就能做）→ ② 把压测结果按上表 jsonl 落盘（加 experiments 目录）→ ③ runner 自动串行跑变体 → ④ 统计与门禁 → ⑤ HTML 报告与前端入口。
    不要一上来做分布式/调度器；本机单实例，诚实、可复现比自动化花哨更重要。
