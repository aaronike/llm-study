#!/usr/bin/env python3
"""Tiny Chrome DevTools Protocol client (stdlib only) for acceptance checks.

It launches headless Chrome with a remote-debugging port, opens a tab, and lets
the caller evaluate JS / click buttons while collecting console errors.  Used to
verify the environment-adaptive console in live and static mode.
"""
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from urllib.parse import urlparse

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

try:  # the Windows console defaults to GBK; the badge uses U+25D0 etc.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# --------------------------------------------------------------------------
# minimal websocket client
# --------------------------------------------------------------------------
class WS:
    def __init__(self, url):
        u = urlparse(url)
        self.sock = socket.create_connection((u.hostname, u.port), timeout=15)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            "GET %s HTTP/1.1\r\nHost: %s:%s\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\nOrigin: http://127.0.0.1\r\n\r\n"
            % (u.path, u.hostname, u.port, key)
        )
        self.sock.sendall(req.encode())
        raw = b""
        while b"\r\n\r\n" not in raw:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("websocket handshake closed")
            raw += chunk
        head, self.buf = raw.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n")[0] + b" ":
            raise RuntimeError("websocket handshake failed: %r" % head[:200])

    def _read_exact(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("websocket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def send(self, obj):
        data = json.dumps(obj).encode()
        header = bytearray([0x81])
        if len(data) < 126:
            header.append(0x80 | len(data))
        elif len(data) < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", len(data))
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", len(data))
        mask = os.urandom(4)
        header += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
        self.sock.sendall(bytes(header) + masked)

    def _send_control(self, opcode, payload=b""):
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes([0x80 | opcode, 0x80 | len(payload)]) + mask + masked)

    def recv(self):
        while True:
            b0, b1 = self._read_exact(2)
            opcode = b0 & 0x0F
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            payload = self._read_exact(length) if length else b""
            if opcode == 0x9:
                self._send_control(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                raise RuntimeError("websocket closed by peer")
            if opcode in (0x1, 0x2):
                return json.loads(payload.decode("utf-8"))


class CDP:
    def __init__(self, ws_url):
        self.ws = WS(ws_url)
        self.msg_id = 0
        self.events = []

    def call(self, method, params=None, timeout=20):
        self.msg_id += 1
        mid = self.msg_id
        self.ws.send({"id": mid, "method": method, "params": params or {}})
        deadline = time.time() + timeout
        while time.time() < deadline:
            msg = self.ws.recv()
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError("%s failed: %s" % (method, msg["error"]))
                return msg.get("result", {})
            self.events.append(msg)
        raise TimeoutError(method)

    def pop_events(self, name):
        found = [e for e in self.events if e.get("method") == name]
        self.events = [e for e in self.events if e.get("method") != name]
        return found

    def wait_event(self, name, timeout=20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            for i, e in enumerate(self.events):
                if e.get("method") == name:
                    return self.events.pop(i)
            msg = self.ws.recv()
            if msg.get("method") == name:
                return msg
            self.events.append(msg)
        raise TimeoutError("event %s" % name)

    def eval(self, expression, await_promise=False, timeout=30):
        result = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
                "userGesture": True,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in result:
            raise RuntimeError("JS exception: %s" % json.dumps(result["exceptionDetails"])[:500])
        return result.get("result", {}).get("value")

    def console_errors(self):
        errors = []
        for e in self.events:
            method = e.get("method")
            params = e.get("params") or {}
            if method == "Runtime.exceptionThrown":
                d = params.get("exceptionDetails") or {}
                text = d.get("text") or ""
                exc = (d.get("exception") or {}).get("description") or ""
                errors.append("exception: %s %s" % (text, exc[:300]))
            elif method == "Runtime.consoleAPICalled" and params.get("type") in ("error", "assert"):
                args = [
                    str((a.get("value") if "value" in a else a.get("description", "")))[:300]
                    for a in params.get("args", [])
                ]
                errors.append("console.%s: %s" % (params.get("type"), " ".join(args)))
            elif method == "Log.entryAdded":
                entry = params.get("entry") or {}
                if entry.get("level") == "error":
                    errors.append("log: %s %s" % (entry.get("text", ""), entry.get("url", "")))
        return errors


# --------------------------------------------------------------------------
# chrome lifecycle
# --------------------------------------------------------------------------
def launch(port=9333):
    profile = tempfile.mkdtemp(prefix="dsh-cdp-")
    proc = subprocess.Popen(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--window-size=1440,1200",
            "--remote-debugging-port=%d" % port,
            "--remote-allow-origins=*",
            "--user-data-dir=" + profile,
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = "http://127.0.0.1:%d" % port
    for _ in range(100):
        try:
            urllib.request.urlopen(base + "/json/version", timeout=1).read()
            return proc, profile, base
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("chrome remote debugging did not come up")


def new_page(base, url):
    req = urllib.request.Request(
        base + "/json/new?" + urllib.parse.quote(url, safe=""), method="PUT"
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def main():
    urls = sys.argv[1:]
    if not urls:
        print("usage: cdp_accept.py <url> [url ...]")
        return 1
    proc, profile, base = launch()
    try:
        for url in urls:
            target = new_page(base, "about:blank")
            cdp = CDP(target["webSocketDebuggerUrl"])
            cdp.call("Runtime.enable")
            cdp.call("Log.enable")
            cdp.call("Page.enable")
            cdp.call("Page.navigate", {"url": url})
            cdp.wait_event("Page.loadEventFired", timeout=30)
            time.sleep(2.5)
            mode = cdp.eval(
                "JSON.stringify({mode:(window.LLM_ENV||{}).mode,"
                "badge:((document.getElementById('llm-env-badge')||{}).textContent||'').trim()})"
            )
            errors = cdp.console_errors()
            print("%s => %s errors=%d" % (url, mode, len(errors)))
            for e in errors[:10]:
                print("    ", e)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
