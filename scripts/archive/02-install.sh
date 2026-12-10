#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /root/install.log) 2>&1
echo "===== $(date -Is) start ====="

# 1) apt 换国内源（USTC）
cat > /etc/apt/sources.list.d/ubuntu.sources <<'EOF'
Types: deb
URIs: https://mirrors.ustc.edu.cn/ubuntu/
Suites: noble noble-updates noble-backports
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: https://mirrors.ustc.edu.cn/ubuntu/
Suites: noble-security
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF

export DEBIAN_FRONTEND=noninteractive
echo "===== $(date -Is) apt update ====="
apt-get update -qq
echo "===== $(date -Is) apt install venv/pip ====="
apt-get install -y -qq python3-venv python3-pip curl ca-certificates

# 2) venv + pip 国内源
echo "===== $(date -Is) create venv ====="
python3 -m venv /opt/venv
mkdir -p /root/.config/pip
cat > /root/.config/pip/pip.conf <<'EOF'
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
timeout = 120
retries = 5
EOF
/opt/venv/bin/pip install -q -U pip

# 3) 安装 vLLM（体积大，约 3-4GB）
echo "===== $(date -Is) pip install vllm ====="
/opt/venv/bin/pip install vllm

echo "===== $(date -Is) verify ====="
/opt/venv/bin/python - <<'PY'
import torch, vllm
print("vllm:", vllm.__version__)
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print(f"vram free/total: {free/2**30:.2f}/{total/2**30:.2f} GiB")
PY
echo "===== $(date -Is) done ====="
