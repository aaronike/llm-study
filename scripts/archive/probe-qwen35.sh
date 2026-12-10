#!/usr/bin/env bash
set -uo pipefail

echo "=== vLLM registry 里的 qwen 条目 ==="
grep -riE '"qwen[0-9._a-z]*"' /opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/registry.py | head -40

echo
echo "=== 是否有 qwen3_5 字样 ==="
grep -rl "qwen3_5\|Qwen3_5" /opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/ 2>/dev/null | head -10

echo
echo "=== transformers 5.25.1 是否认识 qwen3_5 ==="
/opt/venv/bin/python - <<'PY'
import transformers, json
print("transformers:", transformers.__version__)
try:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    hits = [k for k in CONFIG_MAPPING_NAMES if "qwen" in k.lower()]
    print("config mappings:", hits)
except Exception as e:
    print("mapping err:", e)
PY

echo
echo "=== 模型 config.json（远程）==="
curl -sS -m 20 "https://hf-mirror.com/Qwen/Qwen3.5-9B/raw/main/config.json" | head -60
