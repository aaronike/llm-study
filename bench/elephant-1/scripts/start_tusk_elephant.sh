#!/usr/bin/env bash
# Start Elephant-1 9B (Base Labs / Baseten) on Tusk 0.3.2 with INT8 weights.
#
# Host-tested profile (2026-12-18): RTX 4070 Ti SUPER 16GB, WSL2 Ubuntu 24.04,
# Tusk v0.3.2 Linux/CUDA 12.9 release, CUDA 12.9 user libraries (pip wheels),
# model snapshot at /models/elephant-1. Stop the existing Decision vLLM first:
# Tusk pre-allocates 90% of the 16GB card and Elephant needs the whole GPU.
set -euo pipefail

TUSK=${TUSK:-/opt/tusk/tusk-0.3.2-x86_64-linux-cuda12.9/tusk}
MODEL=${MODEL:-/models/elephant-1}
MODEL_NAME=${MODEL_NAME:-elephant-1}
PORT=${PORT:-8006}
CUDA_LIBS=${CUDA_LIBS:-/opt/tusk/cuda129}

# Tusk dlopens the unversioned cuBLAS/cuBLASLt/NVRTC names. The CUDA 12.9
# wheels contain only the .so.12 files, so cuda129/lib holds symlinks created by
# the deployment setup. /usr/lib/wsl/lib supplies the WSL2 driver shim.
export LD_LIBRARY_PATH="$CUDA_LIBS/lib:$CUDA_LIBS/nvidia/cuda_nvrtc/lib:$CUDA_LIBS/nvidia/cuda_runtime/lib:$CUDA_LIBS/nvidia/cublas/lib:/usr/lib/wsl/lib"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "$TUSK" serve \
  --model "$MODEL" \
  --model-name "$MODEL_NAME" \
  --quant int8 \
  --cpu-embed \
  --no-vision \
  --gpu-memory-utilization 0.90 \
  --max-branch-tokens 16384 \
  --max-request-tokens 65536 \
  --max-batch-requests 32 \
  --host 0.0.0.0 \
  --port "$PORT"
