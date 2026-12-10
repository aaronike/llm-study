#!/usr/bin/env python3
"""Minimal chat UI + same-origin proxy for a local vLLM server.

Serves GET /            -> chat page
       GET /api/models  -> proxied /v1/models
       POST /api/chat   -> proxied /v1/chat/completions
Everything else 404s.
"""
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VLLM = "http://127.0.0.1:8000"
PORT = 8080
ARCH_FILE = Path(__file__).with_name("architecture.html")

PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>本地 vLLM 对话</title>
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --line: #262b35;
    --text: #e6e9ef; --muted: #8b93a3; --accent: #4c8dff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; height: 100vh; display: flex; flex-direction: column;
    background: var(--bg); color: var(--text);
    font: 14px/1.6 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
  }
  header {
    display: flex; align-items: center; gap: 10px;
    padding: 12px 18px; border-bottom: 1px solid var(--line);
    background: var(--panel);
  }
  header .dot { width: 8px; height: 8px; border-radius: 50%; background: #2ecc71; }
  header h1 { font-size: 14px; font-weight: 600; margin: 0; }
  header .model { color: var(--muted); font-size: 12px; margin-left: auto; }
  header .nav {
    margin-left: 12px; color: var(--muted); text-decoration: none; font-size: 12px;
    border: 1px solid var(--line); border-radius: 999px; padding: 3px 11px;
  }
  header .nav:hover { color: var(--text); border-color: var(--accent); }
  #log { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 78%; padding: 10px 14px; border-radius: 12px; white-space: pre-wrap; word-break: break-word; }
  .user { align-self: flex-end; background: var(--accent); color: #fff; border-bottom-right-radius: 4px; }
  .bot  { align-self: flex-start; background: var(--panel); border: 1px solid var(--line); border-bottom-left-radius: 4px; }
  .meta { align-self: flex-start; color: var(--muted); font-size: 11px; margin: -8px 0 0 4px; }
  .err { align-self: flex-start; background: #3a1d1d; border: 1px solid #7a2d2d; color: #ffb4b4; }
  .empty { margin: auto; color: var(--muted); text-align: center; }
  form {
    display: flex; gap: 10px; padding: 14px 18px;
    border-top: 1px solid var(--line); background: var(--panel);
  }
  textarea {
    flex: 1; resize: none; height: 52px; max-height: 160px;
    background: var(--bg); color: var(--text);
    border: 1px solid var(--line); border-radius: 10px;
    padding: 10px 12px; font: inherit; outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  button {
    border: 0; border-radius: 10px; padding: 0 20px; cursor: pointer;
    background: var(--accent); color: #fff; font: inherit; font-weight: 600;
  }
  button:disabled { opacity: .45; cursor: not-allowed; }
</style>
</head>
<body>
<header>
  <span class="dot"></span>
  <h1>本地 vLLM 对话</h1>
  <a class="nav" href="http://localhost:8000/study">架构与监控 →</a>
  <span class="model" id="model">connecting…</span>
</header>

<div id="log">
  <div class="empty" id="empty">在下方输入内容开始对话<br><span style="font-size:12px">Enter 发送 · Shift+Enter 换行</span></div>
</div>

<form id="form">
  <textarea id="input" placeholder="说点什么…" autofocus></textarea>
  <button id="send" type="submit">发送</button>
</form>

<script>
const log = document.getElementById('log');
const form = document.getElementById('form');
const input = document.getElementById('input');
const send = document.getElementById('send');
const empty = document.getElementById('empty');
const history = [];

fetch('/api/models')
  .then(r => r.json())
  .then(d => { document.getElementById('model').textContent = d.data[0].id + ' · ' + d.data[0].max_model_len + ' ctx'; })
  .catch(() => { document.getElementById('model').textContent = 'model unknown'; });

function bubble(text, cls) {
  const el = document.createElement('div');
  el.className = 'msg ' + cls;
  el.textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

function note(text) {
  const el = document.createElement('div');
  el.className = 'meta';
  el.textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  if (empty) empty.remove();

  input.value = '';
  send.disabled = true;
  bubble(text, 'user');
  history.push({ role: 'user', content: text });

  const pending = bubble('思考中…', 'bot');
  const t0 = performance.now();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: document.getElementById('model').textContent.split(' · ')[0],
        messages: history,
        max_tokens: 256,
        temperature: 0.7
      })
    });
    const data = await res.json();
    if (data.error) throw new Error(JSON.stringify(data.error));

    const msg = data.choices[0].message.content;
    pending.textContent = msg;
    history.push({ role: 'assistant', content: msg });

    const dt = ((performance.now() - t0) / 1000).toFixed(2);
    const u = data.usage || {};
    note(`finish=${data.choices[0].finish_reason} · ${u.prompt_tokens}+${u.completion_tokens} tokens · ${dt}s`);
  } catch (err) {
    pending.className = 'msg err';
    pending.textContent = '请求失败：' + err.message;
  } finally {
    send.disabled = false;
    input.focus();
    log.scrollTop = log.scrollHeight;
  }
});

input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    form.requestSubmit();
  }
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path in ("/architecture", "/architecture.html"):
            try:
                self._send(200, ARCH_FILE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
            except OSError:
                self._send(503, "<h1>architecture.html not found</h1>", "text/html; charset=utf-8")
        elif self.path == "/api/models":
            self._proxy_get("/v1/models")
        elif self.path == "/health":
            self._send(200, '{"ok":true}')
        else:
            self._send(404, '{"detail":"Not Found"}')

    def do_POST(self):
        if self.path != "/api/chat":
            self._send(404, '{"detail":"Not Found"}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        req = urllib.request.Request(
            VLLM + "/v1/chat/completions",
            data=raw,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                self._send(200, resp.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())
        except Exception as e:  # noqa: BLE001
            self._send(502, json.dumps({"error": repr(e)}))

    def _proxy_get(self, path):
        try:
            with urllib.request.urlopen(VLLM + path, timeout=15) as resp:
                self._send(200, resp.read())
        except Exception as e:  # noqa: BLE001
            self._send(502, json.dumps({"error": repr(e)}))


if __name__ == "__main__":
    print(f"chat UI on http://0.0.0.0:{PORT} -> {VLLM}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
