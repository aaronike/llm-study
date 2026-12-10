import json
import re

cfg = json.load(open("/models/Qwen3.5-9B/tokenizer_config.json"))
tpl = cfg.get("chat_template") or ""
print("has chat_template:", bool(tpl), "len:", len(tpl))
for kw in ["enable_thinking", "thinking_budget", "reasoning", "reasoning_effort", "no_think"]:
    print(f"  {kw}: {len(re.findall(kw, tpl))}")

for kw in ["enable_thinking", "thinking_budget", "reasoning_effort"]:
    idx = tpl.find(kw)
    if idx >= 0:
        print(f"\n--- context around {kw} ---")
        print(tpl[max(0, idx - 400):idx + 400])
