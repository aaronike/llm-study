#!/usr/bin/env bash
set -u
cd /mnt/c/Users/admin/Documents/deepseek-harness/default-workspace
echo "=== json validate ==="
/opt/venv/bin/python -c "import json; d=json.load(open('wsl-setup/official_scores_extra.json')); print('OK keys:', list(d.keys())); print('Qwen:', d['Qwen3.5-0.8B']); print('Nemotron:', d['Nemotron-3.5-Bolt-E2B'])"
echo "=== files ==="
ls -la wsl-setup/deploy_2models.md wsl-setup/official_scores_extra.json
echo "=== final smoke 8002 ==="
curl -s -X POST http://127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"1+1=?只回答数字"}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
  | /opt/venv/bin/python -c "import sys,json; d=json.load(sys.stdin); print('8002:', d['choices'][0]['message']['content'][:40], '| usage:', d['usage'])"
echo "=== final smoke 8003 ==="
curl -s -X POST http://127.0.0.1:8003/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"nemotron-3.5-bolt-e2b","messages":[{"role":"user","content":"1+1=?只回答数字"}],"max_tokens":8,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
  | /opt/venv/bin/python -c "import sys,json; d=json.load(sys.stdin); print('8003:', d['choices'][0]['message']['content'][:40], '| usage:', d['usage'])"
echo "=== gpu ==="
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
echo "=== ports / pids ==="
ss -ltn | grep -E ':(8001|8002|8003) ' || true
pgrep -af 'vllm serve' | cut -c1-80
