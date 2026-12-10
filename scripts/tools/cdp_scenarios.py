#!/usr/bin/env python3
"""Interaction acceptance checks for the environment-adaptive console."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdp_client import CDP, launch, new_page  # noqa: E402

ROOT = r"C:\Users\admin\Documents\llm-study"
DATA = os.path.join(ROOT, "docs", "data")


def open_page(base, url):
    target = new_page(base, "about:blank")
    cdp = CDP(target["webSocketDebuggerUrl"])
    cdp.call("Runtime.enable")
    cdp.call("Log.enable")
    cdp.call("Page.enable")
    cdp.call("Page.navigate", {"url": url})
    cdp.wait_event("Page.loadEventFired", timeout=30)
    time.sleep(2.5)
    return cdp


def state(cdp):
    return cdp.eval(
        "JSON.stringify({mode:(window.LLM_ENV||{}).mode,"
        "badge:((document.getElementById('llm-env-badge')||{}).textContent||'').trim(),"
        "nav:Array.prototype.map.call(document.querySelectorAll('nav.tabs a'),function(a){return a.getAttribute('href')})})"
    )


def main():
    proc, profile, base = launch()
    failures = []
    try:
        # ---- static: study benchmark button degrades gracefully ----
        cdp = open_page(base, "http://localhost:8099/study.html")
        before = state(cdp)
        status = cdp.eval(
            "(async function(){var b=document.getElementById('b-run');b.click();"
            "await new Promise(function(r){setTimeout(r,1500)});"
            "return JSON.stringify({disabled:b.disabled,status:document.getElementById('b-status').textContent});})()",
            await_promise=True,
        )
        errs = cdp.console_errors()
        print("[static study] state=%s" % before)
        print("  bench click => %s errors=%d" % (status, len(errs)))
        if errs or "静态快照" not in (status or ""):
            failures.append("static study bench: %s %s" % (status, errs))
        cdp.call("Page.close")

        # ---- static: eval start button degrades gracefully ----
        cdp = open_page(base, "http://localhost:8099/eval.html")
        res = cdp.eval(
            "(async function(){var b=document.getElementById('runBtn');"
            "var wasDisabled=!!b.disabled;b.click();"
            "await new Promise(function(r){setTimeout(r,1800)});"
            "var m=document.getElementById('runMsg');"
            "return JSON.stringify({wasDisabled:wasDisabled,msg:m.textContent,cls:m.className});})()",
            await_promise=True,
        )
        errs = cdp.console_errors()
        print("[static eval] run click => %s errors=%d" % (res, len(errs)))
        if errs:
            failures.append("static eval run: %s" % (errs,))
        cdp.call("Page.close")

        # ---- static: model flow is blocked with a hint (no /tokenize request) ----
        cdp = open_page(base, "http://localhost:8099/model.html")
        res = cdp.eval(
            "JSON.stringify({disabled:document.getElementById('flow-run').disabled,"
            "note:document.getElementById('b2').textContent.slice(0,120)})"
        )
        errs = cdp.console_errors()
        print("[static model] flow => %s errors=%d" % (res, len(errs)))
        if errs:
            failures.append("static model flow: %s" % (errs,))
        cdp.call("Page.close")

        # ---- live: nav keeps absolute routes; static: nav rewritten flat ----
        cdp = open_page(base, "http://localhost:8000/study")
        print("[live study] %s" % state(cdp))
        cdp.call("Page.close")
        cdp = open_page(base, "http://localhost:8099/study.html")
        st = json.loads(state(cdp))
        print("[static study] %s" % json.dumps(st, ensure_ascii=False))
        if any(h.startswith("/study") for h in st["nav"]) or "study.html" not in " ".join(st["nav"]):
            failures.append("static nav not rewritten: %s" % st["nav"])
        cdp.call("Page.close")

        # ---- missing snapshot data degrades to a visible "无数据" banner ----
        for page, file in (("kvcache.html", "kvcache.json"),
                           ("quant.html", "quant.json"),
                           ("arch.html", "arch.json")):
            src = os.path.join(DATA, file)
            tmp = src + ".missing-test"
            os.replace(src, tmp)
            try:
                cdp = open_page(base, "http://localhost:8099/" + page)
                res = cdp.eval(
                    "JSON.stringify({banner:((document.getElementById('data-empty')||{}).textContent||'').slice(0,80),"
                    "count:document.querySelectorAll('#data-empty').length,"
                    "mode:(window.LLM_ENV||{}).mode})"
                )
                errs = cdp.console_errors()
                print("[missing %s] %s errors=%d" % (file, res, len(errs)))
                if errs:
                    failures.append("missing %s console errors: %s" % (file, errs))
                if "无数据" not in (res or ""):
                    failures.append("missing %s banner: %s" % (file, res))
                cdp.call("Page.close")
            finally:
                os.replace(tmp, src)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        import shutil
        shutil.rmtree(profile, ignore_errors=True)

    print("\nFAILURES:", json.dumps(failures, ensure_ascii=False, indent=2) if failures else "none")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
