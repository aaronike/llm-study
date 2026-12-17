#!/usr/bin/env bash
set -u
echo '== binaries =='
for b in docker nerdctl uv git; do printf '%s: ' "$b"; command -v "$b" || true; done
echo '== network =='
for url in https://hf-mirror.com https://wheels.vllm.ai/nightly/ https://pypi.tuna.tsinghua.edu.cn/simple/vllm/ https://github.com; do
  code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 15 -I "$url" 2>/dev/null || true)
  printf '%s -> %s\n' "$url" "${code:-ERR}"
done
echo '== nightly index head =='
timeout 25 curl -sSL --max-time 20 https://wheels.vllm.ai/nightly/ | head -c 1200
echo
echo '== python/cuda =='
/opt/venv/bin/python - <<'PY'
import torch, vllm, transformers
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available())
print('vllm', vllm.__version__)
print('transformers', transformers.__version__)
PY
echo '== pip index nightly =='
timeout 90 /opt/venv/bin/pip index versions vllm --pre --extra-index-url https://wheels.vllm.ai/nightly --timeout 15 2>&1 | head -25
