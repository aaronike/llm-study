#!/usr/bin/env bash
# 一键启动：vLLM (:8001) -> 网关/控制台 (:8000) -> 对话页 (:8080)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:-/models/SmolLM2-135M-Instruct}"

bash "$DIR/04-serve.sh" "$MODEL" 8001
echo "waiting for vLLM on :8001 (cold start incl. CUDA graph capture usually 90-180s) ..."
ready=0
for i in $(seq 1 180); do
  if curl -fsS -m 2 -o /dev/null http://127.0.0.1:8001/health 2>/dev/null; then
    echo "vLLM ready after ${i}s"
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" -eq 0 ]; then
  echo "WARN: vLLM not ready after 180s, check /root/vllm.log" >&2
fi

bash "$DIR/06-gateway.sh"
bash "$DIR/05-ui.sh"

echo "-----------------------------------------------"
echo "Console    : http://localhost:8000/study"
echo "API        : http://localhost:8000/v1"
echo "API docs   : http://localhost:8000/docs"
echo "Chat UI    : http://localhost:8080/"
