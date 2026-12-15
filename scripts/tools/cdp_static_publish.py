#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""发布到 GitHub Pages 的静态产物验收（headless Chrome）。

模拟 pages.yml 的构建：把 docs/ 拷到临时目录，删掉需要后端的 deploy.html /
data/deploy.json，再用静态服务器打开，验证：

1. 概览页处于 static 模式，导航**不含**「部署管理」，末尾为「评测」；
2. 页面上没有任何指向 /study/deploy 的链接、没有 data-live-only 元素残留；
3. 「继续阅读」入口从 7 个自动变成 6 个，计数标签同步为「6 个入口」；
4. deploy.html 在产物里返回 404；
5. 其余 8 个页面均 static、无部署链接、无 data-live-only 残留、console error 0。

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
         "models.html", "kvcache.html", "quant.html", "tuning.html"]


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
      entryCount:(document.getElementById('entry-count')||{}).textContent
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
        check("导航末尾为 评测", bool(s["nav"]) and s["nav"][-1] == "评测", str(s["nav"][-1:]))
        check("无 /study/deploy 链接残留", s["deployLinks"] == 0, str(s["deployLinks"]))
        check("无 data-live-only 元素残留", s["liveOnlyLeft"] == 0, str(s["liveOnlyLeft"]))
        check("入口卡片 7 → 6", s["entries"] == 6, str(s["entries"]))
        check("入口计数标签同步", "6" in (s["entryCount"] or ""), str(s["entryCount"]))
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
            ok = (s2["mode"] == "static" and "部署管理" not in s2["nav"]
                  and s2["deployLinks"] == 0 and s2["liveOnlyLeft"] == 0 and not e2)
            check(f"{p}", ok, f"mode={s2['mode']} links={s2['deployLinks']} "
                              f"liveonly={s2['liveOnlyLeft']} err={len(e2)}")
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
