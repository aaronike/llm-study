#!/usr/bin/env python3
"""Focused browser validation + preview screenshots for docs/strata.html (static artifact)."""
import base64
import functools
import http.server
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

ROOT = Path(r"C:\Users\admin\Documents\llm-study")
TOOLS = ROOT / "scripts" / "tools"
sys.path.insert(0, str(TOOLS))
from cdp_client import CDP, launch, new_page  # noqa: E402

DOCS = ROOT / "docs"
OUT = ROOT / "bench" / "qwen4-strata" / "preview"
OUT.mkdir(parents=True, exist_ok=True)

STATE_JS = r"""
JSON.stringify({
  ready: document.body.getAttribute('data-strata-ready'),
  mode: (window.LLM_ENV || {}).mode,
  viewport: {w: window.innerWidth, h: window.innerHeight},
  scrollWidth: document.documentElement.scrollWidth,
  nav: Array.prototype.map.call(document.querySelectorAll('nav.tabs a'), function(a){return a.textContent.trim();}),
  kpis: document.querySelectorAll('.kpi').length,
  errorHidden: (document.getElementById('data-error') || {}).hidden,
  expertCells: document.querySelectorAll('#expert-grid span').length,
  charts: ['decode-chart','prefill-chart'].map(function(id){
    var c=document.getElementById(id);
    if (!c) return {id:id, missing:true};
    var d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
    var n=0; for (var i=3;i<d.length;i+=4) if (d[i]>0) n++;
    return {id:id, w:c.width, h:c.height, inkPixels:n, aria:c.getAttribute('aria-label')};
  }),
  bars: {
    r64: document.querySelectorAll('#ratio-bars-64k .bar-row').length,
    r128: document.querySelectorAll('#ratio-bars-128k .bar-row').length,
    mtp: document.querySelectorAll('#mtp-bars .bar-row').length,
    kv: document.querySelectorAll('#kv-bars .bar-row').length,
    experts: document.querySelectorAll('#expert-bars .bar-row').length
  },
  rows: {
    strata: document.querySelectorAll('#strata-table tbody tr').length,
    llama: document.querySelectorAll('#llama-table tbody tr').length
  },
  tabs: Array.prototype.map.call(document.querySelectorAll('#decode-tabs button'), function(b){
    return {win:b.getAttribute('data-window'), pressed:b.getAttribute('aria-pressed'), active:b.classList.contains('active')};
  }),
  note: (document.getElementById('decode-note') || {}).textContent,
  llamaLegendDisplay: getComputedStyle(document.getElementById('legend-llama')).display,
  noteTextLen: document.querySelectorAll('#decode-note')[0].textContent.length,
  bodyTextHasPlaceholder: /30\/637|QQwen|2\.13 倍/.test(document.body.innerText)
})
"""


def serve(docs):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(docs))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}"


def shot(cdp, name):
    data = cdp.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
    path = OUT / name
    path.write_bytes(base64.b64decode(data["data"]))
    print("screenshot", path.name, path.stat().st_size, "bytes")


def scroll_to(cdp, selector, offset=80):
    cdp.eval(
        "(() => { const el=document.querySelector(%s); if (!el) return false;"
        " const y=el.getBoundingClientRect().top+window.scrollY-%d;"
        " window.scrollTo(0, Math.max(0,y)); return true; })()" % (json.dumps(selector), offset)
    )
    time.sleep(0.35)


def main():
    srv, base = serve(DOCS)
    proc, profile, chrome = launch()
    cdp = None
    try:
        target = new_page(chrome, "about:blank")
        cdp = CDP(target["webSocketDebuggerUrl"])
        cdp.call("Runtime.enable")
        cdp.call("Log.enable")
        cdp.call("Page.enable")
        cdp.call("Emulation.setDeviceMetricsOverride",
                 {"width": 1440, "height": 1100, "deviceScaleFactor": 1, "mobile": False})
        cdp.call("Page.navigate", {"url": base + "/strata.html"})
        cdp.wait_event("Page.loadEventFired", timeout=40)
        deadline = time.time() + 15
        while time.time() < deadline:
            if cdp.eval("document.body.getAttribute('data-strata-ready') === '1'"):
                break
            time.sleep(0.2)
        time.sleep(0.5)
        state = json.loads(cdp.eval(STATE_JS))
        print(json.dumps(state, ensure_ascii=False, indent=2))
        errors = cdp.console_errors()
        print("console errors:", len(errors))
        for e in errors[:5]:
            print(" ", e)

        # Tab interaction: 128K, then 1M
        cdp.eval("document.querySelector('#decode-tabs button[data-window=\"128K\"]').click()")
        time.sleep(0.4)
        print("after 128K:", cdp.eval("(document.getElementById('decode-note')||{}).textContent"))
        cdp.eval("document.querySelector('#decode-tabs button[data-window=\"1M\"]').click()")
        time.sleep(0.4)
        print("after 1M:", cdp.eval("(document.getElementById('decode-note')||{}).textContent"))
        print("1M pressed:", cdp.eval("document.querySelector('#decode-tabs button[data-window=\"1M\"]').getAttribute('aria-pressed')"))
        print("1M legend display:", cdp.eval("getComputedStyle(document.getElementById('legend-llama')).display"))
        print("1M chart aria:", cdp.eval("document.getElementById('decode-chart').getAttribute('aria-label')"))
        cdp.eval("document.querySelector('#decode-tabs button[data-window=\"64K\"]').click()")
        time.sleep(0.3)

        # screenshots at desktop width
        cdp.eval("window.scrollTo(0,0)")
        time.sleep(0.3)
        shot(cdp, "strata-top.png")
        scroll_to(cdp, "#why", 70)
        shot(cdp, "strata-why.png")
        # scroll further to the mechanism card
        cdp.eval("window.scrollBy(0, 760)")
        time.sleep(0.3)
        shot(cdp, "strata-mechanism.png")
        cdp.eval("window.scrollBy(0, 1000)")
        time.sleep(0.3)
        shot(cdp, "strata-mechanism2.png")
        scroll_to(cdp, "#memory", 70)
        shot(cdp, "strata-memory.png")
        cdp.eval("window.scrollBy(0, 700)")
        time.sleep(0.3)
        shot(cdp, "strata-full1m.png")
        scroll_to(cdp, "#claims", 70)
        shot(cdp, "strata-claims.png")
        scroll_to(cdp, "#env", 70)
        shot(cdp, "strata-env.png")

        # mobile width sanity
        cdp.call("Emulation.setDeviceMetricsOverride",
                 {"width": 390, "height": 844, "deviceScaleFactor": 1, "mobile": True})
        cdp.eval("window.scrollTo(0,0)")
        time.sleep(0.6)
        print("mobile metrics:", cdp.eval(
            "JSON.stringify({w:window.innerWidth, scrollW:document.documentElement.scrollWidth,"
            " canvases:Array.prototype.map.call(document.querySelectorAll('canvas.chart'),"
            "function(c){return c.width+'x'+c.height;})})"))
        shot(cdp, "strata-mobile.png")
        errors2 = cdp.console_errors()
        print("console errors after interactions:", len(errors2))
        for e in errors2[:5]:
            print(" ", e)
    finally:
        if cdp is not None:
            try:
                cdp.call("Page.close")
            except Exception:
                pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        srv.shutdown()


if __name__ == "__main__":
    main()
