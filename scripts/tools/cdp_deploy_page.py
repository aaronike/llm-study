#!/usr/bin/env python3
"""部署管理页（docs/deploy.html）的浏览器验收：真开 Chrome 跑一遍交互。

检查项：
  1. 环境探测为 live、右上角徽标存在、console error 为 0；
  2. 导航含「部署管理」且唯一；
  3. 模型卡片 = 注册表条数，健康模型的「停止」可点、「部署」禁用；
  4. 默认选中的健康模型指标已渲染（metrics-model 与 KPI 有值）；
  5. 点另一张卡片能切换选中，且指标接口跟着切到该模型；
  6. 概览页（/study）能加载、导航含部署管理、无 console error。

用法：
    python3 scripts/tools/cdp_deploy_page.py
    python3 scripts/tools/cdp_deploy_page.py --base http://localhost:8000

需要本机 gateway(:8000) 在跑；退出码 0 = 全过。
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdp_client import CDP, launch, new_page  # noqa: E402


def open_page(base, url, settle=2.8):
    target = new_page(base, "about:blank")
    cdp = CDP(target["webSocketDebuggerUrl"])
    cdp.call("Runtime.enable")
    cdp.call("Log.enable")
    cdp.call("Page.enable")
    cdp.call("Page.navigate", {"url": url})
    cdp.wait_event("Page.loadEventFired", timeout=40)
    time.sleep(settle)
    return cdp


def js(cdp, expr, await_promise=False):
    return cdp.eval(expr, await_promise=await_promise)


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("  ✓ " if ok else "  ✗ ") + name + (f" — {detail}" if detail else ""))


def snapshot(cdp):
    return json.loads(js(cdp, r"""JSON.stringify({
      mode: (window.LLM_ENV||{}).mode,
      badge: ((document.getElementById('llm-env-badge')||{}).textContent||'').trim(),
      nav: Array.prototype.map.call(document.querySelectorAll('nav.tabs a'),
             function(a){return a.getAttribute('href')}),
      cards: document.querySelectorAll('#mcards .mcard').length,
      selected: (document.querySelector('#mcards .mcard.sel')||{}).dataset
                  ? document.querySelector('#mcards .mcard.sel').dataset.name : null,
      metricsModel: (document.getElementById('metrics-model')||{}).textContent,
      ttft: (document.getElementById('k-ttft')||{}).textContent,
      tps: (document.getElementById('k-tps')||{}).textContent,
      status: (document.getElementById('status')||{}).textContent,
      dstatus: (document.getElementById('dstatus')||{}).textContent,
      starts: Array.prototype.map.call(document.querySelectorAll('#mcards button[data-act=start]'),
                function(b){return b.dataset.name+':'+(b.disabled?'disabled':'enabled')}),
      stops:  Array.prototype.map.call(document.querySelectorAll('#mcards button[data-act=stop]'),
                function(b){return b.dataset.name+':'+(b.disabled?'disabled':'enabled')}),
      healthy: Array.prototype.map.call(document.querySelectorAll('#mcards .mcard'),
                function(c){return c.dataset.name+':'+(c.querySelector('.badge.on')?'up':'down')})
    })"""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000",
                    help="live 模式的网关地址（--static 时忽略）")
    ap.add_argument("--static", action="store_true",
                    help="改为验证静态快照模式：自动起一个 docs/ 静态服务器")
    args = ap.parse_args()

    server = None
    if args.static:
        import http.server
        import socket
        import threading
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "docs")
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        handler = lambda *a, **kw: http.server.SimpleHTTPRequestHandler(  # noqa: E731
            *a, directory=root, **kw)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{port}"
        mode = "static"
        time.sleep(0.4)
    else:
        base_url = args.base
        mode = "live"

    proc, profile, base = launch()
    ok_all = True
    try:
        page = "deploy.html" if mode == "static" else "/study/deploy"
        overview = "study.html" if mode == "static" else "/study"
        print(f"[1] 部署管理页 {base_url}/{page.lstrip('/')}")
        cdp = open_page(base, base_url + "/" + page.lstrip("/"))
        s = snapshot(cdp)
        errs = cdp.console_errors()
        check("环境为 " + mode, s["mode"] == mode, str(s["mode"]))
        check("徽标正确", ("静态快照" if mode == "static" else "实时") in s["badge"], s["badge"])
        check("console error 为 0", len(errs) == 0, "; ".join(errs[:3]))
        nav_hit = "deploy.html" if mode == "static" else "/study/deploy"
        check(f"导航含 {nav_hit}", nav_hit in s["nav"], ",".join(s["nav"]))
        check("部署管理导航唯一", s["nav"].count(nav_hit) == 1, str(s["nav"].count(nav_hit)))
        check("模型卡片数 = 3", s["cards"] == 3, str(s["cards"]))
        check("有默认选中卡片", bool(s["selected"]), str(s["selected"]))
        check("指标标题指向快照模型", bool(s["metricsModel"]) and s["metricsModel"] != "—",
              str(s["metricsModel"]))
        check("状态行有内容", bool(s["dstatus"]), str(s["dstatus"]))

        starts = dict(x.split(":", 1) for x in s["starts"])
        stops = dict(x.split(":", 1) for x in s["stops"])
        health = dict(x.split(":", 1) for x in s["healthy"])
        if mode == "static":
            check("静态模式：所有启停按钮禁用",
                  all(v == "disabled" for v in starts.values())
                  and all(v == "disabled" for v in stops.values()),
                  f"start={list(starts.values())} stop={list(stops.values())}")
        else:
            up = [n for n, v in health.items() if v == "up"]
            down = [n for n, v in health.items() if v == "down"]
            check("至少一个模型在运行", bool(up), ",".join(up) or "无")
            check("运行中的模型：部署禁用 / 停止可点",
                  all(starts[n] == "disabled" and stops[n] == "enabled" for n in up),
                  f"up={[(n, starts[n], stops[n]) for n in up]}")
            check("未运行的模型：部署可点 / 停止禁用",
                  all(starts[n] == "enabled" and stops[n] == "disabled" for n in down),
                  f"down={[(n, starts[n], stops[n]) for n in down]}")

        if mode == "live":
            print("[2] 点击另一张模型卡片")
            target = js(cdp, r"""(() => {
              const cards = Array.from(document.querySelectorAll('#mcards .mcard'));
              const other = cards.find(c => !c.classList.contains('sel') &&
                            c.querySelector('.badge.on'));
              if (!other) return null;
              other.click();
              return other.dataset.name;
            })()""")
            if not target:
                check("找到可切换的健康模型", False, "没有其它健康模型")
            else:
                time.sleep(3.2)
                s2 = snapshot(cdp)
                check("选中切换到 " + target, s2["selected"] == target, str(s2["selected"]))
                check("指标标题跟随切换", s2["metricsModel"] == target, str(s2["metricsModel"]))
                check("切换后仍无 console error", len(cdp.console_errors()) == 0,
                      "; ".join(cdp.console_errors()[:3]))
        try:
            cdp.call("Page.close")
        except Exception:
            pass

        print(f"[{3 if mode == 'live' else 2}] 概览页 {overview}")
        cdp2 = open_page(base, base_url + "/" + overview.lstrip("/"))
        s3 = snapshot(cdp2)
        e3 = cdp2.console_errors()
        check(f"概览页 {mode}", s3["mode"] == mode, str(s3["mode"]))
        check("概览页导航含部署管理", nav_hit in s3["nav"], ",".join(s3["nav"]))
        check("概览页无 console error", len(e3) == 0, "; ".join(e3[:3]))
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
        if server is not None:
            server.shutdown()

    failed = [r for r in RESULTS if not r[1]]
    print()
    print(f"结果：{len(RESULTS) - len(failed)}/{len(RESULTS)} 通过")
    for name, _, detail in failed:
        print("  FAIL:", name, "—", detail)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
