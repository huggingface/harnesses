"""Single-run, loopback-only, allowlisted HF provider proxy. No global auth in a CLI."""

from __future__ import annotations

import hmac
import json
import math
import re
import secrets
import threading
import time
from datetime import UTC
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from .meter import PROVIDER, ROUTER, LimitReached, reserve, settle


def _backoff_seconds(attempt, retry_after):
    """Bound a Retry-After delay or HTTP date by the existing retry window."""
    try:
        delay = float(retry_after or 0)
    except (ValueError, TypeError, OverflowError):
        try:
            until = parsedate_to_datetime(retry_after)
            if until.tzinfo is None:
                until = until.replace(tzinfo=UTC)
            delay = until.timestamp() - time.time()
        except (ValueError, TypeError, OverflowError, OSError, IndexError):
            delay = 0
    return min(25, max(2 ** (attempt + 1), delay if math.isfinite(delay) else 0))


class ModelProxy(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, run, model, rate, token, done, limit=48):
        self.key = secrets.token_urlsafe(28)
        self.model = model
        self.run_id = run
        self.rate = rate
        self.token = token
        self.done = done
        self.limit = limit
        self.calls = 0
        self.errors = []
        self.times = []
        self.final_acks = 0
        self.client = httpx.Client(
            timeout=httpx.Timeout(115, connect=15), follow_redirects=False
        )
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_port}/v1"

    def __enter__(self):
        self.thread = threading.Thread(
            target=self.serve_forever, args=(0.05,), daemon=True
        )
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.thread.join()
        self.server_close()
        self.client.close()
        self.token = None

    def handle_error(self, *args):
        self.errors.append("client_connection_error")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args, **kwargs):
        pass

    def respond(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def fail(self, code, reason):
        return self.respond(
            code, {"error": {"message": reason, "type": "atlas_gateway", "code": code}}
        )

    def ack(self, stream):
        s = self.server
        s.final_acks += 1
        text = "Submission recorded."
        base = {
            "id": "atlas-local-completion",
            "model": s.model,
            "created": int(time.time()),
        }
        if stream:
            d = dict(
                **base,
                object="chat.completion.chunk",
                choices=[
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": text},
                        "finish_reason": None,
                    }
                ],
            )
            end = dict(
                **base,
                object="chat.completion.chunk",
                choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
            return self.respond(
                200,
                (
                    "data: "
                    + json.dumps(d)
                    + "\n\ndata: "
                    + json.dumps(end)
                    + "\n\ndata: [DONE]\n\n"
                ).encode(),
                "text/event-stream",
            )
        return self.respond(
            200,
            dict(
                **base,
                object="chat.completion",
                choices=[
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
            ),
        )

    def do_POST(self):
        s = self.server
        self.connection.settimeout(15)
        if self.path != "/v1/chat/completions" or not hmac.compare_digest(
            self.headers.get("Authorization", ""), "Bearer " + s.key
        ):
            return self.fail(403, "Unrecognized endpoint")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size < 2**20:
                return self.fail(413, "Request too large")
            raw = self.rfile.read(size)
            if (
                s.token.encode() in raw
                or s.key.encode() in raw
                or re.search(rb"(?:hf_|fbt_)[A-Za-z0-9]{24,}", raw)
            ):
                s.errors.append("credential_blocked")
                return self.fail(403, "Credential blocked")
            data = json.loads(raw)
            if (
                not isinstance(data, dict)
                or data.get("model") != s.model
                or not isinstance(data.get("messages"), list)
            ):
                raise ValueError
            stream = bool(data.get("stream", False))
            if s.done.is_set():
                return self.ack(stream)
            if [t["function"]["name"] for t in data.get("tools", [])] != [
                "atlas_project"
            ]:
                raise ValueError
            payload = {
                "model": s.model + ":" + PROVIDER,
                "messages": data["messages"],
                "tools": data["tools"],
                "temperature": 0.2,
                "max_tokens": 32768,
                "stream": stream,
            }
            if stream:
                payload["stream_options"] = {"include_usage": True}
            for m in payload["messages"]:
                content = m.get("content")
                if isinstance(content, list):
                    if not all(c.get("type") == "text" for c in content):
                        raise ValueError
                    m["content"] = "\n".join(c["text"] for c in content)
        except (TypeError, ValueError, KeyError, AttributeError):
            s.errors.append("invalid_client_payload")
            return self.fail(
                400, "Expected selected model, text and atlas_project tool"
            )
        with s.lock:
            if s.done.is_set():
                return self.ack(stream)
            for attempt in range(3):
                if s.done.is_set():
                    return self.ack(stream)
                if s.calls >= s.limit:
                    s.errors.append("model_turn_limit")
                    return self.fail(400, "Model turn limit")
                try:
                    cid = reserve(s.run_id, s.model, s.rate, 32768)
                except LimitReached:
                    s.errors.append("budget_limit")
                    return self.fail(400, "Budget reached")
                s.calls += 1
                usage = None
                reported_model = None
                status = "transport_error"
                started = time.monotonic()
                started_response = False
                try:
                    with s.client.stream(
                        "POST",
                        ROUTER + "/chat/completions",
                        json=payload,
                        headers={
                            "Authorization": "Bearer " + s.token,
                            "Content-Type": "application/json",
                        },
                    ) as res:
                        status = str(res.status_code)
                        if res.status_code != 200:
                            res.read()
                            if (
                                res.status_code in (429, 500, 502, 503, 504)
                                and attempt < 2
                            ):
                                time.sleep(
                                    _backoff_seconds(
                                        attempt, res.headers.get("Retry-After")
                                    )
                                )
                                continue
                            s.errors.append("provider_http_" + status)
                            return self.fail(
                                400, "Inference provider returned HTTP " + status
                            )
                        if not stream:
                            body = res.read()
                            data = json.loads(body)
                            usage = data.get("usage")
                            reported_model = data.get("model")
                            return self.respond(200, body)
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        started_response = True
                        connected = True
                        for line in res.iter_lines():
                            if (
                                line.startswith("data:")
                                and line[5:].strip() != "[DONE]"
                            ):
                                try:
                                    frame = json.loads(line[5:])
                                    if frame.get("usage"):
                                        usage = frame["usage"]
                                    if frame.get("model"):
                                        reported_model = frame["model"]
                                    if frame.get("error"):
                                        s.errors.append("stream_error")
                                except ValueError:
                                    pass
                            if connected:
                                try:
                                    self.wfile.write((line + "\n").encode())
                                    self.wfile.flush()
                                except OSError:
                                    connected = False
                        return
                except (httpx.HTTPError, ValueError, TimeoutError, OSError) as e:
                    s.errors.append(type(e).__name__)
                    if not started_response:
                        return self.fail(400, "Provider transport error")
                    return
                finally:
                    settle(cid, status, usage, reported_model)
                    s.times.append(round(time.monotonic() - started, 2))
