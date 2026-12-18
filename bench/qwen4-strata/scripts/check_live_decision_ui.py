#!/usr/bin/env python3
"""Browser smoke check for the live gateway pages (Windows Python + Chrome).

Usage: python check_live_decision_ui.py [base-url]
Checks the final decision comparison table and the SystemOne/model subpages.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))
from cdp_client import CDP, launch, new_page  # noqa: E402

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
EXPECTED = json.loads(
    (ROOT / "docs" / "data" / "decision-evals.json").read_text(encoding="utf-8")
)


def open_page(chrome, url: str) -> CDP:
    tab = new_page(chrome, "about:blank")
    cdp = CDP(tab["webSocketDebuggerUrl"])
    cdp.call("Runtime.enable")
    cdp.call("Log.enable")
    cdp.call("Page.enable")
    cdp.call("Page.navigate", {"url": url})
    cdp.wait_event("Page.loadEventFired", timeout=40)
    time.sleep(2.8)
    return cdp


def main() -> int:
    proc, profile, chrome = launch()
    results: list[tuple[str, bool, str]] = []
    try:
        cdp = open_page(chrome, BASE + "/study/eval#decision-compare")
        state = json.loads(cdp.eval(r"""JSON.stringify({
          mode: (window.LLM_ENV || {}).mode,
          section: !!document.getElementById('decision-compare'),
          visibleText: ((document.getElementById('decision-compare') || {}).innerText || ''),
          systems: document.querySelectorAll('.dec-sys').length,
          sysNames: Array.prototype.map.call(
            document.querySelectorAll('.dec-name'),
            function(e){ return e.textContent.trim(); }
          ),
          rows: document.querySelectorAll('table.dectable tbody tr').length,
          rowTexts: Array.prototype.map.call(
            document.querySelectorAll('table.dectable tbody tr'),
            function(r){ return r.innerText.replace(/\s+/g, ' ').trim(); }
          ),
          headers: Array.prototype.map.call(
            document.querySelectorAll('table.dectable thead th'),
            function(e){ return e.textContent.trim(); }
          ),
          tags: Array.prototype.map.call(
            document.querySelectorAll('.dec-tag'),
            function(e){ return e.textContent.trim(); }
          ),
          notes: document.querySelectorAll('.dec-notes li').length,
          top: Math.round(document.getElementById('decision-compare').getBoundingClientRect().top),
          scrollY: Math.round(window.scrollY)
        })"""))
        errs = cdp.console_errors()
        exp_systems = [
            EXPECTED["systems"][key]["name"]
            for key in ("systemone", "elephant", "qwen", "deepseek", "deepseek_thinking")
        ]
        exp_rows = EXPECTED["rows"]
        exp_tags = []
        for row in exp_rows:
            for key in ("qwen", "deepseek", "deepseek_thinking"):
                tag = (row.get(key) or {}).get("tag")
                if tag:
                    exp_tags.append(tag)
        exp_values = []
        for row in exp_rows:
            values = []
            for key in (
                "systemone", "elephant", "qwen", "deepseek", "deepseek_thinking", "jev", "official"
            ):
                cell = row.get(key) or {}
                values += [cell.get("display"), cell.get("sub"), cell.get("tag")]
            exp_values.append([v for v in values if v])
        values_ok = (
            len(state["rowTexts"]) == len(exp_rows)
            and all(
                all(v in row_text for v in values)
                for row_text, values in zip(state["rowTexts"], exp_values)
            )
        )
        exp_notes = len(EXPECTED["notes"])
        exp_headers = [
            "测评集", "Nemotron-3.5-Decision-8B 本机", "Elephant-1 9B 本机", "Strata+Qwen 本机",
            "DeepSeek 本机 · thinking off", "DeepSeek 本机 · thinking on",
            "JEV 公开", "官方参考",
        ]
        results += [
            ("live eval mode", state["mode"] == "live", str(state["mode"])),
            ("decision section", state["section"], ""),
            (f"{len(exp_systems)} system cards", state["systems"] == len(exp_systems),
             str(state["systems"])),
            ("system card names", state["sysNames"] == exp_systems, str(state["sysNames"])),
            (f"{len(exp_rows)} table rows", state["rows"] == len(exp_rows), str(state["rows"])),
            ("header columns", state["headers"] == exp_headers, str(state["headers"])),
            ("no SystemOne model label", "SystemOne" not in state["visibleText"], ""),
            (f"{len(exp_tags)} one-hot tags", state["tags"] == exp_tags, str(state["tags"])),
            (f"{exp_notes} notes", state["notes"] == exp_notes, str(state["notes"])),
            ("snapshot values loaded from JSON",
             values_ok,
             "; ".join(
                 row_text[:180] for row_text in state["rowTexts"][:1]
             )),
            ("live eval console errors", not errs, "; ".join(errs[:3])),
            ("hash scroll to decision", state["scrollY"] > 0 and 0 <= state["top"] <= 160,
             f"top={state['top']} scrollY={state['scrollY']}"),
        ]
        print(
            "eval live:",
            json.dumps(
                {k: v for k, v in state.items() if k not in ("rowTexts", "visibleText")},
                ensure_ascii=False,
            ),
        )
        try:
            cdp.call("Page.close")
        except Exception:
            pass

        cdp = open_page(chrome, BASE + "/study/systemone")
        s = json.loads(cdp.eval(r"""JSON.stringify({
          mode: (window.LLM_ENV || {}).mode,
          h1: (document.querySelector('h1') || {}).textContent,
          top: ((document.querySelector('nav.tabs a.active') || {}).textContent || '').trim(),
          subtabs: Array.prototype.map.call(document.querySelectorAll('nav.subtabs a'), function(a){return a.textContent.trim()}),
          sub: ((document.querySelector('nav.subtabs a.active') || {}).textContent || '').trim()
        })"""))
        errs1 = cdp.console_errors()
        results += [
            ("live systemone mode", s["mode"] == "live", str(s["mode"])),
            ("systemone h1", "SystemOne 决策模型" in (s["h1"] or ""), (s["h1"] or "")[:80]),
            ("systemone tab", s["top"] == "模型", s["top"]),
            ("systemone 3 subtabs", s["subtabs"] == ["多模型", "谱系", "SystemOne 原理"], str(s["subtabs"])),
            ("systemone active", s["sub"] == "SystemOne 原理", s["sub"]),
            ("live systemone console errors", not errs1, "; ".join(errs1[:3])),
        ]
        print("systemone live:", json.dumps(s, ensure_ascii=False))
        try:
            cdp.call("Page.close")
        except Exception:
            pass

        cdp = open_page(chrome, BASE + "/study/model")
        m = json.loads(cdp.eval(r"""JSON.stringify({
          mode: (window.LLM_ENV || {}).mode,
          subtabs: Array.prototype.map.call(document.querySelectorAll('nav.subtabs a'), function(a){return a.textContent.trim()})
        })"""))
        errs2 = cdp.console_errors()
        results += [
            ("live model mode", m["mode"] == "live", str(m["mode"])),
            ("model 3 subtabs", m["subtabs"] == ["多模型", "谱系", "SystemOne 原理"], str(m["subtabs"])),
            ("live model console errors", not errs2, "; ".join(errs2[:3])),
        ]
        print("model live:", json.dumps(m, ensure_ascii=False))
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

    failed = [r for r in results if not r[1]]
    for name, ok, detail in results:
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))
    print(f"{len(results) - len(failed)}/{len(results)} passed")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
