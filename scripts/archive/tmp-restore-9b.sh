#!/usr/bin/env bash
# 恢复 :8001 Qwen3.5-9B 实例（原启动命令，2026-12-10 12:07 记录于 /proc/5207/cmdline）
# 仅在 lead 决定恢复 9B 时执行：bash tmp-restore-9b.sh
set -e
mkdir -p /models/.run
cd /root
nohup /opt/venv/bin/python3 /opt/venv/bin/vllm serve /models/Qwen3.5-9B \
  --served-model-name qwen3.5-9b --host 0.0.0.0 --port 8001 \
  --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 --quantization fp8_per_tensor \
  --trust-remote-code --disable-log-requests --kv-cache-memory=1200000000 \
  -cc '{"cudagraph_mode":"PIECEWISE","mode":"NONE","cudagraph_capture_sizes":[1]}' \
  > /models/.run/vllm-qwen9b.log 2>&1 &
echo $! > /root/vllm-qwen.pid
echo "started pid $(cat /root/vllm-qwen.pid); log /models/.run/vllm-qwen9b.log"
