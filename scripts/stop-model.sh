#!/usr/bin/env bash
# 停止一个已注册的 vLLM 模型实例（按注册表里的模型路径匹配进程）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REG="$ROOT/server/model_registry.json"
NAME="${1:-}"
MPATH="$(/opt/venv/bin/python - "$REG" "$NAME" <<'PY'
import json, sys
reg = json.load(open(sys.argv[1]))
m = next((x for x in reg["models"] if x["name"] == sys.argv[2]), None)
print(m["path"] if m else "")
PY
)"
if [ -z "$MPATH" ]; then echo "model not found: $NAME"; exit 1; fi
pids=$(pgrep -f "vllm serve $MPATH" || true)
if [ -z "$pids" ]; then echo "[$NAME] not running"; exit 0; fi
for p in $pids; do kill "$p" 2>/dev/null && echo "[$NAME] killed pid $p"; done
