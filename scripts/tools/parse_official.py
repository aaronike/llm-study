#!/usr/bin/env python3
"""Extract the Qwen3.5-9B column from the model card's benchmark tables."""
import html
import json
import re
import urllib.request

URL = "https://hf-mirror.com/Qwen/Qwen3.5-9B/raw/main/README.md"
_req = urllib.request.Request(URL, headers={"User-Agent": "curl/8.5.0"})
README = urllib.request.urlopen(_req, timeout=60).read().decode("utf-8", "replace")

# 标题行里找列名顺序
header = re.search(r"<thead>(.*?)</thead>", README, re.S)
cols = re.findall(r"<th[^>]*>(.*?)</th>", header.group(1), re.S) if header else []
cols = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in cols]
print("columns:", cols)

target_idx = None
for i, c in enumerate(cols):
    if "3.5-9B" in c:
        target_idx = i
print("Qwen3.5-9B column index:", target_idx, "->", cols[target_idx] if target_idx else None)

rows = []
for tr in re.findall(r"<tr>(.*?)</tr>", README, re.S):
    cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
    cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in cells]
    if len(cells) < len(cols) or target_idx is None:
        continue
    if len(cells) == 1:
        rows.append(("__group__", cells[0]))
        continue
    name = cells[0]
    val = cells[target_idx]
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", val):
        rows.append((name, float(val)))

print("\n=== 组/任务/分数 ===")
group = ""
out = {}
for k, v in rows:
    if k == "__group__":
        group = v
        print(f"\n[{group}]")
        continue
    print(f"  {k:32s} {v}")
    out[k] = {"score": v, "group": group}

with open("/mnt/c/Users/admin/Documents/deepseek-harness/default-workspace/wsl-setup/qwen35_official.json",
          "w", encoding="utf-8") as fh:
    json.dump({"model": "Qwen3.5-9B", "source": URL, "scores": out}, fh,
              ensure_ascii=False, indent=2)
print("\nentries:", len(out))
