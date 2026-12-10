#!/usr/bin/env bash
set -euo pipefail
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/models/.hf
export HF_HUB_DISABLE_XET=1
MODEL_ID="${1:-HuggingFaceTB/SmolLM2-135M-Instruct}"
LOCAL="/models/$(basename "$MODEL_ID")"
mkdir -p "$LOCAL"

echo "downloading $MODEL_ID -> $LOCAL"
/opt/venv/bin/python - "$MODEL_ID" "$LOCAL" <<'PY'
import sys
from huggingface_hub import snapshot_download
model_id, local = sys.argv[1], sys.argv[2]
p = snapshot_download(
    repo_id=model_id,
    local_dir=local,
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.md"],
    max_workers=8,
)
print("snapshot:", p)
PY
echo "--- files ---"
ls -la "$LOCAL" | head -20
du -sh "$LOCAL"
