#!/usr/bin/env python3
"""静态站发布前自检（GitHub Pages 项目子路径部署）。

`docs/` 是发布目录，站点挂在 `https://<user>.github.io/<repo>/` 这种**子路径**下。
页面里的绝对路径（`/study/...`、`/study/api/*`、`/v1/*`、`/docs`）不是错误——
`docs/assets/runtime.js` 会在静态模式下把它们接住：

  * `API_MAP`：绝对 API 路径 → `data/*.json` 快照（GET）；
  * `PAGE_MAP`：绝对导航 `/study/xxx` → 扁平的 `xxx.html`；
  * `/docs`：没有静态对应物，导航项会被移除；
  * 其余写请求：返回 503 JSON，页面走既有的降级提示。

所以本脚本检查的是**覆盖关系**，不是"禁止绝对路径"：

1. 9 个页面 + `assets/runtime.js` 齐全，页面不是空壳；
2. `docs/data/*.json` 全部可解析，`overview.json` 有模型分数；
3. `API_MAP` 指向的每个快照文件都真实存在；
4. 页面里每个绝对 `<a href>` 都能被 `PAGE_MAP` 接住（或属于已知的 `/docs`）；
5. 页面里每个绝对 `fetch()` 都能被 `API_MAP` 接住，或在 API 命名空间内（走优雅 404/503）；
6. 资源类绝对路径（`<script src="/…">`、`<link href="/…">`、`<img src="/…">`）→ 子路径部署必坏，直接 FAIL；
7. 同目录 `*.html` 链接都存在。

用法：
    python3 scripts/tools/check_static_site.py
    python3 scripts/tools/check_static_site.py --docs docs --json

退出码：0 = 通过（允许 WARN）；1 = 有 FAIL；2 = 参数/目录错误。仅用标准库。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

PAGES = [
    "index.html", "study.html", "deploy.html", "model.html", "models.html",
    "arch.html", "tuning.html", "kvcache.html", "quant.html", "eval.html",
]

CORE_DATA = ["overview.json", "models.json", "tasks.json", "benchmarks.json"]

# --- 页面里的绝对路径（按上下文分类） ---
ASSET_ABS_RE = re.compile(
    r"""<(script|link|img|iframe|source|video|audio)\b[^>]*?\b(?:src|href)\s*=\s*["'](/[^"']*)""",
    re.I)
ANCHOR_ABS_RE = re.compile(r"""<a\b[^>]*?\bhref\s*=\s*["'](/(?![/])[^"']*)["']""", re.I)
FETCH_ABS_RE = re.compile(r"""fetch\s*\(\s*["'`](/[^"'`\s]*)["'`]""", re.I)
PAGE_LINK_RE = re.compile(r"""\bhref\s*=\s*["']([A-Za-z0-9_.\-]+\.html)(?:#[^"']*)?["']""", re.I)
API_NS_RE = re.compile(r"^/(?:study/api|api|v1)(?:/|$)")

# runtime.js 里“已知的、不在 PAGE_MAP 里”的绝对导航（会被移除）
KNOWN_DROPPED_NAV = {"/docs"}


class Report:
    def __init__(self):
        self.items = []

    def ok(self, code, msg): self.items.append(("PASS", code, msg))
    def warn(self, code, msg): self.items.append(("WARN", code, msg))
    def fail(self, code, msg): self.items.append(("FAIL", code, msg))
    def count(self, level): return sum(1 for i in self.items if i[0] == level)

    def emit(self, as_json=False):
        if as_json:
            print(json.dumps({
                "ok": self.count("FAIL") == 0,
                "summary": {k: self.count(k) for k in ("PASS", "WARN", "FAIL")},
                "items": [{"level": l, "code": c, "message": m} for l, c, m in self.items],
            }, ensure_ascii=False, indent=2))
            return
        icon = {"PASS": "✓", "WARN": "!", "FAIL": "✗"}
        for level, code, msg in self.items:
            print(f" {icon[level]} [{level}] {code}: {msg}")
        print()
        print("汇总: {} passed / {} warnings / {} failures".format(
            self.count("PASS"), self.count("WARN"), self.count("FAIL")))


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def parse_js_map(src, name):
    """从 runtime.js 中取出 `var NAME = { ... }` 的对象字面量（键/值均为字符串）。"""
    m = re.search(r"\bvar\s+%s\s*=\s*\{(.*?)\n\s*\};" % re.escape(name), src, re.S)
    if not m:
        return None
    body = m.group(1)
    return dict(re.findall(r"""["']([^"']+)["']\s*:\s*["']([^"']+)["']""", body))


def check_pages(docs, rep):
    for name in PAGES:
        path = os.path.join(docs, name)
        if not os.path.isfile(path):
            rep.fail("page-missing", f"{name} 缺失" +
                     ("（站点根路径会 404，请跑 deploy/export_static.py）" if name == "index.html" else ""))
            continue
        size = os.path.getsize(path)
        if size < 500:
            rep.fail("page-tiny", f"{name} 只有 {size} B，疑似导出失败")
        else:
            rep.ok("page", f"{name} ({size} B)")
    if not os.path.isfile(os.path.join(docs, "index.html")):
        pass


def check_data(docs, rep):
    ddir = os.path.join(docs, "data")
    if not os.path.isdir(ddir):
        rep.fail("data-dir", "docs/data/ 目录不存在")
        return
    seen = set()
    for fn in sorted(os.listdir(ddir)):
        if not fn.endswith(".json"):
            continue
        seen.add(fn)
        path = os.path.join(ddir, fn)
        try:
            doc = json.loads(read_text(path))
        except Exception as exc:  # noqa: BLE001
            rep.fail("json-invalid", f"data/{fn} 解析失败: {type(exc).__name__}: {exc}")
            continue
        if doc in ({}, [], None, ""):
            rep.fail("json-empty", f"data/{fn} 是空文档")
        else:
            rep.ok("json", f"data/{fn} ({os.path.getsize(path)} B)")
    for fn in CORE_DATA:
        if fn not in seen:
            rep.fail("data-missing", f"核心快照 data/{fn} 缺失")

    ov = os.path.join(ddir, "overview.json")
    if os.path.isfile(ov):
        try:
            doc = json.loads(read_text(ov))
            models = doc.get("models") if isinstance(doc, dict) else None
            if not isinstance(models, list) or not models:
                rep.fail("overview-shape", "overview.json 的 models 为空：评测矩阵会整页空白")
            else:
                total = sum(len(m.get("scores") or {}) for m in models if isinstance(m, dict))
                if total == 0:
                    rep.fail("overview-shape", "overview.json 里没有任何模型分数")
                else:
                    rep.ok("overview-shape", f"overview.json: {len(models)} 个模型 / {total} 个分数格")
        except Exception:  # noqa: BLE001
            pass


def check_runtime_map(docs, rep):
    """解析 runtime.js 的 API_MAP / PAGE_MAP，并校验映射目标存在。"""
    path = os.path.join(docs, "assets", "runtime.js")
    if not os.path.isfile(path):
        rep.fail("runtime-missing", "assets/runtime.js 缺失：静态模式无法加载数据/改写导航")
        return None, None
    src = read_text(path)
    api_map = parse_js_map(src, "API_MAP")
    page_map = parse_js_map(src, "PAGE_MAP")
    if api_map is None:
        rep.fail("runtime-map", "runtime.js 里找不到 API_MAP")
    if page_map is None:
        rep.fail("runtime-map", "runtime.js 里找不到 PAGE_MAP")
    if api_map is None or page_map is None:
        return api_map, page_map

    rep.ok("runtime", f"assets/runtime.js ({len(src)} B): API_MAP {len(api_map)} 项 / PAGE_MAP {len(page_map)} 项")

    for api_path, rel in sorted(api_map.items()):
        target = os.path.join(docs, rel.replace("/", os.sep))
        if not os.path.isfile(target):
            rep.fail("api-map-target", f"API_MAP[{api_path}] -> {rel} 文件不存在（静态模式会 404）")
    for nav_path, rel in sorted(page_map.items()):
        target = os.path.join(docs, rel)
        if not os.path.isfile(target):
            rep.fail("page-map-target", f"PAGE_MAP[{nav_path}] -> {rel} 文件不存在")
    return api_map, page_map


def check_page_paths(docs, rep, api_map, page_map):
    if api_map is None or page_map is None:
        return
    for name in PAGES:
        path = os.path.join(docs, name)
        if not os.path.isfile(path):
            continue
        text = read_text(path)

        # 1) 资源绝对路径：子路径部署必坏
        for tag, abs_path in ASSET_ABS_RE.findall(text):
            # <link rel="icon" href="/..."> 之类也算
            rep.fail("asset-abs", f'{name}: <{tag.lower()}> 使用绝对路径 "{abs_path}"，子路径部署会 404')

        # 2) 导航绝对路径：必须能被 PAGE_MAP 接住
        for abs_path in sorted(set(ANCHOR_ABS_RE.findall(text))):
            clean = abs_path.split("#")[0].split("?")[0].rstrip("/") or "/"
            if clean in page_map:
                continue
            if clean in KNOWN_DROPPED_NAV:
                continue
            rep.fail("nav-unmapped", f'{name}: 导航 href="{abs_path}" 不在 PAGE_MAP 里，静态模式下会跳到不存在的路径')

        # 3) 绝对 fetch：必须能被 API_MAP 接住，或落在 API 命名空间（优雅 404/503）
        for abs_path in sorted(set(FETCH_ABS_RE.findall(text))):
            clean = abs_path.split("#")[0].split("?")[0].rstrip("/") or "/"
            if clean in api_map:
                continue
            if API_NS_RE.match(clean):
                rep.warn("api-unmapped", f"{name}: fetch(\"{abs_path}\") 未映射到快照，静态模式返回 404/503 优雅降级")
                continue
            rep.warn("fetch-unmapped", f"{name}: fetch(\"{abs_path}\") 不在 API 命名空间，静态模式由写操作分支返回 503（确认是 POST）")

        # 4) 同目录页面链接
        for page in sorted(set(PAGE_LINK_RE.findall(text))):
            if page in PAGES:
                continue
            if not os.path.isfile(os.path.join(docs, page)):
                rep.fail("page-ref", f"{name} 链接到不存在的 {page}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="静态站（docs/）发布前自检")
    ap.add_argument("--docs", default="docs", help="静态站目录，默认 docs")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.docs):
        print(f"错误: 找不到目录 {args.docs}（请在仓库根目录执行）", file=sys.stderr)
        return 2

    rep = Report()
    check_pages(args.docs, rep)
    check_data(args.docs, rep)
    api_map, page_map = check_runtime_map(args.docs, rep)
    check_page_paths(args.docs, rep, api_map, page_map)
    rep.emit(as_json=args.json)
    return 0 if rep.count("FAIL") == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
