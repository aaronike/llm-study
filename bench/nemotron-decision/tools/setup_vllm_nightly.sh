#!/usr/bin/env bash
set -euo pipefail
VENV=/opt/venv-nemotron
PARENT=/opt/venv

if [ ! -x "$VENV/bin/python" ]; then
  /usr/bin/python3.12 -m venv "$VENV"
fi
SITE="$VENV/lib/python3.12/site-packages"
cat > "$SITE/_parent_venv.pth" <<'PTH'
/opt/venv/lib/python3.12/site-packages
PTH

echo '== python/base packages visible to new venv =='
"$VENV/bin/python" - <<'PY'
import sys, torch, transformers
print("python", sys.version.split()[0])
print("sys.path[0:4]", sys.path[:4])
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("transformers", transformers.__version__)
PY

echo '== install vllm nightly (isolated venv, parent deps shared) =='
export PIP_DISABLE_PIP_VERSION_CHECK=1
"$VENV/bin/pip" install --pre --upgrade \
  --extra-index-url https://wheels.vllm.ai/nightly \
  --timeout 60 vllm

echo '== verify version and model support =='
"$VENV/bin/python" - <<'PY'
import importlib.metadata as m, importlib.util as u
print("vllm", m.version("vllm"))
print("torch", m.version("torch"))
spec = u.find_spec("vllm.model_executor.models.nemotron_decision")
print("nemotron_decision_spec", spec)
from vllm.model_executor.models.registry import ModelRegistry
names = ModelRegistry.get_supported_archs()
print("NemotronForDecision" in names, sorted(n for n in names if "Nemotron" in n or "Decision" in n))
PY
