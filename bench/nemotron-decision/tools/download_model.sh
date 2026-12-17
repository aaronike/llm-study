#!/usr/bin/env bash
set -euo pipefail
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=180
if /opt/venv/bin/python -c 'import hf_transfer' >/dev/null 2>&1; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
  echo "hf_transfer enabled"
fi

REPO="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
DEST="/models/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
mkdir -p "$DEST"
echo "download_start=$(date -Is) repo=$REPO dest=$DEST"
/opt/venv/bin/python -u - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
path = snapshot_download(
    repo_id=repo,
    repo_type="model",
    local_dir=dest,
    max_workers=8,
)
print("snapshot_path=", path)
PY
echo "download_done=$(date -Is)"
du -sh "$DEST"
find "$DEST" -maxdepth 1 -type f -printf '%f %s\n' | sort
