#!/usr/bin/env python3
"""Static-browser smoke test for the SystemOne page and eval decision panel.

Uses a temporary copy of docs/ with a mock decision-evals.json, so the real
snapshot is never modified. Run with Windows Python (Chrome + CDP are Windows).
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))
from cdp_client import CDP, launch, new_page  # noqa: E402

MOCK = {
    "generated_at": "2026-12-17 00:00",
    "meta": "mock for UI test",
    "systems": {
        "systemone": {"name": "Nemotron-3.5-Decision-8B", "role": "原生概率", "detail": "vLLM"},
        "elephant": {"name": "Elephant-1 9B", "role": "原生概率", "detail": "Tusk 0.3.2 · INT8"},
        "qwen": {"name": "Qwen4-35B-A3B on Strata", "role": "chat 适配 · one-hot", "detail": "Strata"},
        "deepseek": {"name": "DeepSeek V4.1 Flash 1214 on OpenCode Go", "role": "chat 适配 · one-hot", "detail": "OpenCode Go"},
        "deepseek_thinking": {"name": "DeepSeek V4.1 Flash 1214 on OpenCode Go (thinking on)", "role": "chat 适配 · one-hot", "detail": "OpenCode Go · thinking enabled"},
    },
    "rows": [
        {
            "id": "when2call",
            "name": "When2Call",
            "scale": "3,652 题",
            "metric": "accuracy",
            "systemone": {"display": "90.83%"},
            "elephant": {"display": "88.00%"},
            "qwen": {"display": "45.67%"},
            "deepseek": {"display": "67.50%"},
            "deepseek_thinking": {"display": "68.00%"},
            "jev": {"display": "81.65%", "sub": "Jev 1.14"},
            "official": {"display": "91.48%", "sub": "Nemotron 官方"},
        },
        {
            "id": "evalsafe",
            "name": "EvalSafe O*NET",
            "scale": "7,500 题",
            "metric": "overall_performance",
            "systemone": {"display": "0.8706", "sub": "argmax 准确率 75.61%"},
            "elephant": {"display": "0.9000", "sub": "argmax 准确率 85.00%"},
            "qwen": {"display": "0.5000", "sub": "argmax 准确率 80.00%", "tag": "one-hot"},
            "deepseek": {"display": "0.8400", "sub": "argmax 准确率 78.00%", "tag": "one-hot"},
            "deepseek_thinking": {"display": "0.8500", "sub": "argmax 准确率 80.00%", "tag": "one-hot"},
            "jev": {"display": "0.9339", "sub": "Jev 1.13"},
            "official": {"display": "AA 83", "sub": "异口径组件分"},
        },
    ],
    "notes": ["mock note 1", "mock note 2"],
}


def free_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def open_page(chrome, url):
    tab = new_page(chrome, "about:blank")
    cdp = CDP(tab["webSocketDebuggerUrl"])
    cdp.call("Runtime.enable")
    cdp.call("Log.enable")
    cdp.call("Page.enable")
    cdp.call("Page.navigate", {"url": url})
    cdp.wait_event("Page.loadEventFired", timeout=40)
    time.sleep(2.5)
    return cdp


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="dec-ui-"))
    site = tmp / "site"
    shutil.copytree(ROOT / "docs", site, ignore=shutil.ignore_patterns("screenshots"))
    (site / "data" / "decision-evals.json").write_text(
        json.dumps(MOCK, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    port = free_port()
    handler = lambda *a, **kw: http.server.SimpleHTTPRequestHandler(  # noqa: E731
        *a, directory=str(site), **kw
    )
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    proc, profile, chrome = launch()
    results = []
    try:
        base = f"http://127.0.0.1:{port}"
        cdp = open_page(chrome, base + "/eval.html")
        state = json.loads(cdp.eval(r"""JSON.stringify({
          mode: (window.LLM_ENV || {}).mode,
          section: !!document.getElementById('decision-compare'),
          visibleText: ((document.getElementById('decision-compare') || {}).innerText || ''),
          systems: document.querySelectorAll('.dec-sys').length,
          sysNames: Array.prototype.map.call(document.querySelectorAll('.dec-name'), function(e){return e.textContent.trim()}),
          headers: Array.prototype.map.call(document.querySelectorAll('table.dectable thead th'), function(e){return e.textContent.trim()}),
          rows: document.querySelectorAll('table.dectable tbody tr').length,
          firstRow: ((document.querySelector('table.dectable tbody tr') || {}).innerText || '').replace(/\s+/g,' ').trim(),
          tags: Array.prototype.map.call(document.querySelectorAll('.dec-tag'), function(e){return e.textContent.trim()}),
          notes: document.querySelectorAll('.dec-notes li').length,
          link: document.querySelector('#decision-compare a[href]') ? document.querySelector('#decision-compare a[href]').getAttribute('href') : '',
          scrollY: window.scrollY
        })"""))
        errs = cdp.console_errors()
        results.append(("eval mode static", state["mode"] == "static", state["mode"]))
        results.append(("eval decision section", state["section"], ""))
        results.append(("eval 5 system cards", state["systems"] == 5, str(state["systems"])))
        results.append(("eval 5 card names", state["sysNames"] == [
            MOCK["systems"]["systemone"]["name"],
            MOCK["systems"]["elephant"]["name"],
            MOCK["systems"]["qwen"]["name"],
            MOCK["systems"]["deepseek"]["name"],
            MOCK["systems"]["deepseek_thinking"]["name"],
        ], str(state["sysNames"])))
        results.append(("eval 8 table headers", state["headers"] == [
            "测评集", "Nemotron-3.5-Decision-8B 本机", "Elephant-1 9B 本机", "Strata+Qwen 本机", "DeepSeek 本机 · thinking off",
            "DeepSeek 本机 · thinking on", "JEV 公开", "官方参考",
        ], str(state["headers"])))
        results.append(("eval no SystemOne model label", "SystemOne" not in state["visibleText"], ""))
        results.append(("eval 2 table rows", state["rows"] == 2, str(state["rows"])))
        results.append(("eval one-hot tag", "one-hot" in state["tags"], str(state["tags"])))
        results.append(("eval mock notes", state["notes"] == 2, str(state["notes"])))
        results.append(("eval static rewrite target link", state["link"] == "systemone.html", str(state["link"])))
        results.append(("eval chrome console errors", not errs, "; ".join(errs[:3])))
        print("eval state:", json.dumps(state, ensure_ascii=False)[:800])
        try:
            cdp.call("Page.close")
        except Exception:
            pass

        cdp = open_page(chrome, base + "/systemone.html")
        s1 = json.loads(cdp.eval(r"""JSON.stringify({
          mode: (window.LLM_ENV || {}).mode,
          h1: (document.querySelector('h1') || {}).textContent,
          topActive: ((document.querySelector('nav.tabs a.active') || {}).textContent || '').trim(),
          subtabs: Array.prototype.map.call(document.querySelectorAll('nav.subtabs a'), function(a){return a.textContent.trim()}),
          subActive: ((document.querySelector('nav.subtabs a.active') || {}).textContent || '').trim(),
          h2s: document.querySelectorAll('h2').length
        })"""))
        errs1 = cdp.console_errors()
        results.append(("systemone mode static", s1["mode"] == "static", s1["mode"]))
        results.append(("systemone active model", s1["topActive"] == "模型", s1["topActive"]))
        results.append(("systemone 3 subtabs", s1["subtabs"] == ["多模型", "谱系", "SystemOne 原理"], str(s1["subtabs"])))
        results.append(("systemone active subtab", s1["subActive"] == "SystemOne 原理", s1["subActive"]))
        results.append(("systemone no console errors", not errs1, "; ".join(errs1[:3])))
        print("systemone state:", json.dumps(s1, ensure_ascii=False)[:600])
        try:
            cdp.call("Page.close")
        except Exception:
            pass

        cdp = open_page(chrome, base + "/eval.html#decision-compare")
        s2 = json.loads(cdp.eval(r"""JSON.stringify({
          hash: location.hash,
          rows: document.querySelectorAll('table.dectable tbody tr').length,
          top: Math.round(document.getElementById('decision-compare').getBoundingClientRect().top),
          scrollY: Math.round(window.scrollY)
        })"""))
        print("eval hash state:", json.dumps(s2, ensure_ascii=False))
        results.append(("eval hash rows loaded", s2["rows"] == 2, str(s2["rows"])))
        results.append(("eval hash scrolled to section", s2["scrollY"] > 0, str(s2["scrollY"])))
        try:
            cdp.call("Page.close")
        except Exception:
            pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
        srv.shutdown()
    failed = [r for r in results if not r[1]]
    for name, ok, detail in results:
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))
    print(f"{len(results) - len(failed)}/{len(results)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
