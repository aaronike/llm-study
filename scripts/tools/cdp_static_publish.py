#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""发布到 GitHub Pages 的静态产物验收（headless Chrome）。

模拟 pages.yml 的构建：把 docs/ 拷到临时目录，删掉需要后端的 deploy.html /
data/deploy.json，再用静态服务器打开，验证：

1. 概览页处于 static 模式，一级导航只有「概览、模型、架构、调优、评测」（部署管理隐藏）；
2. 页面上没有任何指向 /study/deploy 的链接、没有 data-live-only 元素残留；
3. 「继续阅读」入口从 8 个自动变成 7 个，计数标签同步为「7 个入口」；
4. deploy.html 在产物里返回 404；
5. 其余页面均 static、无部署链接、无 data-live-only 残留、console error 0；
6. 分组页面的父级高亮与二级栏目正确（模型、调优、评测），调优组包含
   KV Cache / 量化 / KV 分离 / P-D 三个专题子页，并检查对应章节入口。

用法：
    python3 scripts/tools/cdp_static_publish.py

需要本机有 Chrome（路径见 cdp_client.CHROME）。退出码 0 = 全过。
"""
import http.server
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdp_client import CDP, launch, new_page  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(ROOT, "docs")
EXCLUDED = ["deploy.html", os.path.join("data", "deploy.json")]
PAGES = ["index.html", "study.html", "arch.html", "eval.html", "model.html",
         "models.html", "systemone.html", "kvcache.html", "quant.html", "pd.html",
         "strata.html", "tuning.html"]

TOP_NAV = ["概览", "模型", "架构", "调优", "评测"]

# page -> (active primary section, secondary tab labels, active secondary tab)
GROUP_EXPECT = {
    "arch.html": ("架构", [], ""),
    "eval.html": ("评测", ["评测控制台", "Strata 实测"], "评测控制台"),
    "model.html": ("模型", ["多模型", "谱系", "SystemOne 原理"], "多模型"),
    "models.html": ("模型", ["多模型", "谱系", "SystemOne 原理"], "谱系"),
    "systemone.html": ("模型", ["多模型", "谱系", "SystemOne 原理"], "SystemOne 原理"),
    "kvcache.html": ("调优", ["调优手册", "KV Cache", "量化", "KV 分离 / P-D"], "KV Cache"),
    "quant.html": ("调优", ["调优手册", "KV Cache", "量化", "KV 分离 / P-D"], "量化"),
    "pd.html": ("调优", ["调优手册", "KV Cache", "量化", "KV 分离 / P-D"], "KV 分离 / P-D"),
    "strata.html": ("评测", ["评测控制台", "Strata 实测"], "Strata 实测"),
    "tuning.html": ("调优", ["调优手册", "KV Cache", "量化", "KV 分离 / P-D"], "调优手册"),
}


def serve(dirpath):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    handler = lambda *a, **kw: http.server.SimpleHTTPRequestHandler(  # noqa: E731
        *a, directory=dirpath, **kw)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def open_page(chrome, url):
    t = new_page(chrome, "about:blank")
    cdp = CDP(t["webSocketDebuggerUrl"])
    cdp.call("Runtime.enable")
    cdp.call("Log.enable")
    cdp.call("Page.enable")
    cdp.call("Page.navigate", {"url": url})
    cdp.wait_event("Page.loadEventFired", timeout=40)
    time.sleep(2.5)
    return cdp


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("  ✓ " if ok else "  ✗ ") + name + (f" — {detail}" if detail else ""))


def state(cdp):
    return json.loads(cdp.eval(r"""JSON.stringify({
      mode:(window.LLM_ENV||{}).mode,
      nav:Array.prototype.map.call(document.querySelectorAll('nav.tabs a'),
            function(a){return a.textContent.trim()}),
      deployLinks:document.querySelectorAll('a[href="/study/deploy"],a[href="deploy.html"]').length,
      liveOnlyLeft:document.querySelectorAll('[data-live-only]').length,
      entries:document.querySelectorAll('.entries .entry').length,
      entryCount:(document.getElementById('entry-count')||{}).textContent,
      topActive:((document.querySelector('nav.tabs a.active')||{}).textContent||'').trim(),
      subtabs:Array.prototype.map.call(document.querySelectorAll('nav.subtabs a'),
              function(a){return a.textContent.trim()}),
      subActive:((document.querySelector('nav.subtabs a.active')||{}).textContent||'').trim(),
      subpageLinks:Array.prototype.map.call(document.querySelectorAll('a[data-subpage-link]'),
              function(a){return a.getAttribute('href')})
    })"""))


def main():
    tmp = tempfile.mkdtemp(prefix="pages-artifact-")
    site = os.path.join(tmp, "site")
    shutil.copytree(DOCS, site)
    for rel in EXCLUDED:
        p = os.path.join(site, rel)
        if os.path.exists(p):
            os.remove(p)
    srv, base = serve(site)
    proc, profile, chrome = launch()
    try:
        print(f"[1] 概览页 (产物 {base})")
        cdp = open_page(chrome, base + "/study.html")
        s = state(cdp)
        errs = cdp.console_errors()
        check("模式 static", s["mode"] == "static", str(s["mode"]))
        check("导航不含 部署管理", "部署管理" not in s["nav"], str(s["nav"]))
        check("一级导航收拢为 5 项", s["nav"] == TOP_NAV, str(s["nav"]))
        check("无 /study/deploy 链接残留", s["deployLinks"] == 0, str(s["deployLinks"]))
        check("无 data-live-only 元素残留", s["liveOnlyLeft"] == 0, str(s["liveOnlyLeft"]))
        check("入口卡片 8 → 7", s["entries"] == 7, str(s["entries"]))
        check("入口计数标签同步", "7" in (s["entryCount"] or ""), str(s["entryCount"]))
        check("console error 为 0", not errs, "; ".join(errs[:3]))
        try:
            cdp.call("Page.close")
        except Exception:
            pass

        print("\n[2] deploy.html 应不在产物里")
        try:
            urllib.request.urlopen(base + "/deploy.html", timeout=5)
            check("deploy.html 返回 404", False, "仍可访问")
        except urllib.error.HTTPError as exc:
            check("deploy.html 返回 404", exc.code == 404, str(exc.code))
        except Exception as exc:  # noqa: BLE001
            check("deploy.html 返回 404", False, str(exc))

        print("\n[3] 其余页面")
        for p in PAGES:
            if p in ("index.html", "study.html"):
                continue
            cdp2 = open_page(chrome, base + "/" + p)
            s2 = state(cdp2)
            e2 = cdp2.console_errors()
            exp_top, exp_subtabs, exp_subactive = GROUP_EXPECT[p]
            nav_ok = (s2["topActive"] == exp_top and s2["subtabs"] == exp_subtabs
                      and s2["subActive"] == exp_subactive)
            ok = (s2["mode"] == "static" and "部署管理" not in s2["nav"]
                  and s2["deployLinks"] == 0 and s2["liveOnlyLeft"] == 0 and not e2 and nav_ok)
            check(f"{p}", ok, f"mode={s2['mode']} links={s2['deployLinks']} "
                              f"liveonly={s2['liveOnlyLeft']} err={len(e2)} "
                              f"top={s2['topActive']} sub={s2['subtabs']} subActive={s2['subActive']}")
            if p == "tuning.html":
                check("调优的量化 / KV Cache / KV 分离章节含子页链接",
                      {"quant.html", "kvcache.html", "pd.html"} <= set(s2["subpageLinks"]),
                      str(s2["subpageLinks"]))
            try:
                cdp2.call("Page.close")
            except Exception:
                pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)
        srv.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [r for r in RESULTS if not r[1]]
    print()
    print(f"结果：{len(RESULTS) - len(failed)}/{len(RESULTS)} 通过")
    for name, _, detail in failed:
        print("  FAIL:", name, "—", detail)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
