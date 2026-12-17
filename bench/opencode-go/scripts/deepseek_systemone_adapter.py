#!/usr/bin/env python3
"""SystemOne-compatible adapter backed by OpenCode Go chat completions.

The prompt rendering, option parsing, one-hot answer encoding and HTTP server
semantics are inherited from the Qwen baseline adapter in
bench/qwen4-strata/scripts/qwen_systemone_adapter.py. Only the worker is
replaced: it calls OpenCode Go's OpenAI-compatible Chat Completions endpoint
for DeepSeek V4.1 Flash. Thinking is disabled by default and can be enabled
with --thinking enabled; --max-tokens and --max-total-tokens set the per-call
and run token limits.

Run with WSL Python:
    /opt/venv/bin/python deepseek_systemone_adapter.py \
        --port 8005 --api-key-file /path/to/opencode-go.api_key \
        --call-log /path/to/calls.jsonl

The API key is read from --api-key-file (or OPENCODE_GO_API_KEY) and is never
written to logs or printed by this script.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import threading
import time
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parents[3]
QWEN_SCRIPTS = REPO_ROOT / "bench" / "qwen4-strata" / "scripts"
sys.path.insert(0, str(QWEN_SCRIPTS))

from qwen_systemone_adapter import (  # noqa: E402
    AdapterHandler,
    CallLogger,
    Processor,
)

DEFAULT_API_URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
DEFAULT_API_MODEL = "deepseek-v4.1-flash"
DEFAULT_KEY_FILE = str(Path.home() / ".config" / "opencode-go" / "api_key")
DEFAULT_MAX_TOTAL_TOKENS = 300_000_000


class OpenCodeGoWorker:
    """Thread-safe OpenCode Go client used as the Processor's model worker."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.api_url = str(args.api_url)
        self.model = str(args.api_model or args.model_name)
        self.api_key = self._load_key(args)
        self.timeout = (30.0, float(args.request_timeout))
        self.max_total_tokens = int(args.max_total_tokens)

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "llm-study-decision-eval/1.0",
            "x-opencode-session": args.session_id,
        }
        self._local = threading.local()
        self._usage_lock = threading.Lock()
        self._usage = {
            "successful_calls": 0,
            "http_attempts": 0,
            "failed_requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "allowance": 0.0,
            "list_cost": 0.0,
        }

    @staticmethod
    def _load_key(args: argparse.Namespace) -> str:
        env_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
        if env_key:
            return env_key
        path_text = str(args.api_key_file or "").strip()
        if not path_text:
            raise SystemExit(
                "missing API key: pass --api-key-file or set OPENCODE_GO_API_KEY"
            )
        path = Path(path_text).expanduser()
        if not path.is_file():
            raise SystemExit(f"API key file not found: {path}")
        key = path.read_text(encoding="utf-8").lstrip("\ufeff").strip()
        if not key:
            raise SystemExit(f"API key file is empty: {path}")
        return key

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(self.headers)
            self._local.session = session
        return session

    def _budget_exhausted(self) -> bool:
        with self._usage_lock:
            used = self._usage["prompt_tokens"] + self._usage["completion_tokens"]
        return used >= self.max_total_tokens

    def _record_success(self, usage: dict[str, Any]) -> None:
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        opencode = usage.get("opencode") or {}
        with self._usage_lock:
            self._usage["successful_calls"] += 1
            self._usage["prompt_tokens"] += prompt
            self._usage["completion_tokens"] += completion
            self._usage["reasoning_tokens"] += int(details.get("reasoning_tokens") or 0)
            self._usage["cached_tokens"] += int(prompt_details.get("cached_tokens") or 0)
            try:
                self._usage["allowance"] += float(opencode.get("allowance") or 0.0)
                self._usage["list_cost"] += float(opencode.get("list_cost") or 0.0)
            except (TypeError, ValueError):
                pass

    def usage_snapshot(self) -> dict[str, Any]:
        with self._usage_lock:
            snapshot = dict(self._usage)
        snapshot["total_tokens"] = (
            snapshot["prompt_tokens"] + snapshot["completion_tokens"]
        )
        snapshot["max_total_tokens"] = self.max_total_tokens
        snapshot["model"] = self.model
        snapshot["api_url"] = self.api_url
        return snapshot

    @staticmethod
    def _error_brief(response: requests.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and "error" in payload:
                return json.dumps(payload["error"], ensure_ascii=False)[:800]
            return json.dumps(payload, ensure_ascii=False)[:800]
        except Exception:
            return (response.text or "")[:800]

    def ask(self, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
        if self._budget_exhausted():
            return {
                "ok": False,
                "error": f"token budget exhausted: {self.max_total_tokens} tokens",
            }
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(self.args.temperature),
            "top_p": float(self.args.top_p),
            "stream": False,
            "thinking": {"type": self.args.thinking},
        }
        attempts = max(1, int(self.args.http_retries) + 1)
        last_error = "request not sent"
        last_status: int | None = None
        last_response: requests.Response | None = None
        for i in range(attempts):
            if i:
                time.sleep(self._retry_delay(last_status, i, last_response))
            started = time.monotonic()
            try:
                with self._usage_lock:
                    self._usage["http_attempts"] += 1
                response = self._session().post(
                    self.api_url, json=body, timeout=self.timeout
                )
                elapsed = time.monotonic() - started
                last_status = response.status_code
                last_response = response
                if response.status_code == 200:
                    payload = response.json()
                    choices = payload.get("choices") or []
                    if choices:
                        message = choices[0].get("message") or {}
                        usage = payload.get("usage") or {}
                        self._record_success(usage)
                        return {
                            "ok": True,
                            "content": message.get("content") or "",
                            "finish_reason": choices[0].get("finish_reason"),
                            "usage": usage,
                            "client_elapsed_s": round(elapsed, 3),
                        }
                    last_error = "HTTP 200 without choices: " + json.dumps(
                        payload, ensure_ascii=False
                    )[:800]
                else:
                    last_error = (
                        f"HTTP {response.status_code}: {self._error_brief(response)}"
                    )
                    if response.status_code not in {
                        408,
                        409,
                        425,
                        429,
                        500,
                        502,
                        503,
                        504,
                    }:
                        break
            except (requests.RequestException, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
        with self._usage_lock:
            self._usage["failed_requests"] += 1
        return {"ok": False, "error": last_error, "status": last_status}

    def _retry_delay(
        self,
        status: int | None,
        attempt_index: int,
        response: requests.Response | None,
    ) -> float:
        if status in (429, 503):
            try:
                if response is not None:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after and float(retry_after) <= 120:
                        return float(retry_after)
            except (TypeError, ValueError, AttributeError):
                pass
        base = float(self.args.retry_backoff) * (2 ** (attempt_index - 1))
        return min(60.0, base) + random.uniform(0, 0.5)

    def close(self) -> None:
        return None


class DeepSeekProcessor(Processor):
    """The shared Qwen Processor, with DeepSeek-labelled progress and response id."""

    def process(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a non-empty object")
        request_id = uuid.uuid4().hex
        answers: dict[str, Any] = {}
        total_prompt = 0
        total_completion = 0
        for question_id, question in questions.items():
            if not isinstance(question, dict):
                raise ValueError(f"question {question_id!r} must be an object")
            answer, usage = self._answer_question(
                question,
                state,
                request_id=request_id,
                question_id=str(question_id),
            )
            answers[str(question_id)] = answer
            total_prompt += usage["prompt_tokens"]
            total_completion += usage["completion_tokens"]
            snapshot = self._snapshot()
            if snapshot["question_calls"] % self.args.progress_every == 0:
                elapsed = time.monotonic() - self.started
                rate = snapshot["question_calls"] / elapsed if elapsed else 0.0
                totals = self.worker.usage_snapshot()
                print(
                    "[deepseek-adapter] "
                    f"questions={snapshot['question_calls']} model_calls={snapshot['model_calls']} "
                    f"parse_errors={snapshot['parse_errors']} retries={snapshot['parse_retries']} "
                    f"rate={rate:.2f}/s elapsed={elapsed:.0f}s "
                    f"tokens={totals['total_tokens']}/{self.args.max_total_tokens} "
                    f"allowance=${totals['allowance']:.6f}",
                    flush=True,
                )
        return {
            "id": "systemone-deepseek-" + request_id,
            "object": "systemone",
            "created": int(time.time()),
            "model": self.args.model_name,
            "answers": answers,
            "usage": {
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "total_tokens": total_prompt + total_completion,
            },
        }


class DeepSeekAdapterHandler(AdapterHandler):
    """Static adapter endpoints; POST is inherited from the Qwen handler."""

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        processor = self.server.processor
        if path == "/health":
            self._send(
                200,
                {
                    "status": "ok",
                    "loaded": True,
                    "service": "systemone-opencode-go-adapter",
                    "model": processor.args.model_name,
                },
            )
            return
        if path in ("/v1/models", "/v1/model"):
            self._send(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": processor.args.model_name,
                            "object": "model",
                            "owned_by": "opencode-go-adapter",
                            "max_model_len": processor.args.max_context,
                        }
                    ],
                },
            )
            return
        if path in ("/usage", "/v1/usage"):
            self._send(200, processor.worker.usage_snapshot())
            return
        self._send(404, {"error": f"not found: {path}"})


class DeepSeekAdapterServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], processor: Processor):
        super().__init__(address, DeepSeekAdapterHandler)
        self.processor = processor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8005)
    parser.add_argument("--model-name", default=DEFAULT_API_MODEL)
    parser.add_argument("--api-model", default=DEFAULT_API_MODEL)
    parser.add_argument("--api-url", default=os.environ.get("OPENCODE_GO_CHAT_URL", DEFAULT_API_URL))
    parser.add_argument(
        "--api-key-file",
        default=os.environ.get("OPENCODE_GO_KEY_FILE", DEFAULT_KEY_FILE),
    )
    parser.add_argument(
        "--session-id",
        default=os.environ.get("OPENCODE_GO_SESSION", ""),
    )
    parser.add_argument("--max-context", type=int, default=1_000_000)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--thinking", choices=("disabled", "enabled"), default="disabled")
    parser.add_argument("--parse-retries", type=int, default=1)
    parser.add_argument("--http-retries", type=int, default=4)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--max-total-tokens", type=int, default=DEFAULT_MAX_TOTAL_TOKENS)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--call-log", default="")
    args = parser.parse_args()
    if not args.session_id:
        args.session_id = "ses_" + uuid.uuid4().hex[:24]

    logger = CallLogger(args.call_log, enabled=bool(args.call_log))
    worker = OpenCodeGoWorker(args)
    processor = DeepSeekProcessor(args, worker, logger)
    server = DeepSeekAdapterServer((args.host, args.port), processor)

    def _stop(signum: int, frame: Any) -> None:  # noqa: ARG001
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(
        f"[deepseek-adapter] ready http://{args.host}:{args.port}/v1/systemone "
        f"api={args.api_url} model={args.model_name} thinking={args.thinking} "
        f"session={args.session_id} max_total_tokens={args.max_total_tokens}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print(
            "[deepseek-adapter] usage "
            + json.dumps(worker.usage_snapshot(), ensure_ascii=False),
            flush=True,
        )
        worker.close()
        logger.close()


if __name__ == "__main__":
    main()
