#!/usr/bin/env bash
# 手工复现 native mmlu_pro prompt，检查 0.8B 原始输出（判断是抽取失败还是答错）
set -u
export HF_ENDPOINT=https://hf-mirror.com
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
PORT=${1:-8002}
MODEL=${2:-qwen3.5-0.8b}
N=${3:-8}
/opt/venv/bin/python - "$PORT" "$MODEL" "$N" <<'PY'
import json, sys, random, urllib.request
port, model, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
from datasets import load_dataset
ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
idx = list(range(len(ds)))
random.Random(1234).shuffle(idx)
idx = sorted(idx[:100])[:n]
letters = "ABCDEFGHIJ"
for k, i in enumerate(idx, 1):
    ex = ds[i]
    opts = [str(o) for o in (ex.get("options") or []) if str(o).strip()]
    lines = ["Answer the following multiple-choice question.",
             "Reply with ONLY the letter of the correct option (for example: C). Do not explain.",
             "", "Question: " + str(ex.get("question", "")), ""]
    for j, c in enumerate(opts):
        lines.append(f"{letters[j]}. {c}")
    lines += ["", "Answer:"]
    prompt = "\n".join(lines)
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": 245, "temperature": 0, "top_p": 1.0,
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    out = d["choices"][0]["message"].get("content") or ""
    print(f"--- q{k} gold={ex.get('answer')} prompt_tokens={d['usage']['prompt_tokens']} out={out[:220]!r}")
PY
