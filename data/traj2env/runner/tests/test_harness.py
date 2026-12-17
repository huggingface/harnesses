"""Exercise real, isolated JS clients against a deterministic loopback-only fake."""

from __future__ import annotations

import json
import secrets
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from atlas.harness import run_agent

MODEL = "Qwen/Qwen4-35B-A3B"
PROMPT = (
    "Use the provided project tool to repair the synthetic task. Submit once finished."
)
ACTS = [
    {"op": "list"},
    {"op": "read", "path": "demo.py"},
    {"op": "write", "path": "demo.py", "content": "x = 1\n"},
    {"op": "edit", "path": "demo.py", "old": "1", "content": "2"},
    {"op": "test"},
    {"op": "submit"},
]


@contextmanager
def provider(actions, *, delay=0, fail=False):
    calls = []
    key = "mock-" + secrets.token_urlsafe(25)

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            size = int(self.headers["Content-Length"])
            data = json.loads(self.rfile.read(size))
            idx = len(calls)
            calls.append(
                (self.path, self.headers.get("Authorization") == "Bearer " + key, data)
            )
            if delay:
                time.sleep(delay)
            if fail:
                self.send_error(400, "fake provider unavailable")
                return
            name = "atlas_project"
            stream = data.get("stream")
            msg = {"role": "assistant"}
            reason = "stop"
            if idx < len(actions):
                action = actions[idx]
                f = {"name": name, "arguments": json.dumps(action)}
                tool = {"type": "function", "id": "call_" + str(idx), "function": f}
                msg.update(content=None, tool_calls=[tool])
                reason = "tool_calls"
            else:
                msg["content"] = "Finished"
            usage = {"prompt_tokens": 23, "completion_tokens": 6, "total_tokens": 29}
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def send(delta, stop=None, usage=None):
                        obj = {
                            "id": "chatcmpl-test",
                            "created": int(time.time()),
                            "model": MODEL,
                            "object": "chat.completion.chunk",
                            "choices": [
                                {"index": 0, "delta": delta, "finish_reason": stop}
                            ],
                        }
                        if usage is not None:
                            obj["usage"] = usage
                        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")

                    send({"role": "assistant"})
                    if reason == "tool_calls":
                        send(
                            {
                                "tool_calls": [
                                    dict(tool, index=0, function=dict(f, arguments=""))
                                ]
                            }
                        )
                        send(
                            {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": f["arguments"]},
                                    }
                                ]
                            }
                        )
                    else:
                        send({"content": msg["content"]})
                    send({}, reason, usage)
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    body = json.dumps(
                        {
                            "id": "chatcmpl-test",
                            "created": int(time.time()),
                            "model": MODEL,
                            "object": "chat.completion",
                            "usage": usage,
                            "choices": [
                                {"index": 0, "message": msg, "finish_reason": reason}
                            ],
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Mock) as http:
        t = threading.Thread(target=http.serve_forever, args=(0.05,), daemon=True)
        t.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}/v1", key, calls
        finally:
            http.shutdown()
            t.join()


@pytest.mark.parametrize("harness", ["pi", "opencode"])
def test_calls(harness, tmp_path, monkeypatch):
    spy = []
    secret = "sentinel-" + secrets.token_urlsafe(12)
    monkeypatch.setenv("HF_TOKEN", secret)

    def project(a):
        spy.append(a)
        return {
            "ok": True,
            "output": "Received " + a["op"],
            "done": a["op"] == "submit",
        }

    with provider(ACTS) as (url, key, calls):
        result = run_agent(
            harness, MODEL, PROMPT, url, key, project, tmp_path, timeout=20
        )
    assert result["status"] == "submitted", result
    assert result["returncode"] == 0
    assert spy == ACTS
    assert len(calls) == len(ACTS) + 1
    for path, authorized, body in calls:
        assert path == "/v1/chat/completions"
        assert authorized
        assert body["model"] == MODEL
        assert [t["function"]["name"] for t in body["tools"]] == ["atlas_project"]
        raw = json.dumps(body)
        assert secret not in raw and key not in raw and PROMPT in raw
    for f in tmp_path.iterdir():
        contents = f.read_text()
        assert key not in contents and secret not in contents
    assert (tmp_path / result["events"]).stat().st_size


@pytest.mark.parametrize("harness", ["pi", "opencode"])
@pytest.mark.parametrize(
    "reason", ["finished_without_submit", "infrastructure_error", "timeout"]
)
def test_failure_modes(harness, reason, tmp_path):
    timeout = 0.1 if reason == "timeout" else 15
    with provider(
        [],
        fail=reason == "infrastructure_error",
        delay=0.5 if reason == "timeout" else 0,
    ) as (url, key, calls):
        result = run_agent(
            harness,
            "zai-org/GLM-5.3-Flash",
            PROMPT,
            url,
            key,
            lambda action: None,
            tmp_path,
            timeout=timeout,
        )
    assert not result["submitted"]
    assert result["status"] == reason, result
    if reason == "timeout":
        assert result["elapsed_s"] < 2
    else:
        assert len(calls) == 1


def test_bridge_terminal_and_failure():
    from atlas.harness import _Bridge

    processed = []

    def project(action):
        processed.append(action)
        return {"output": "ok", "ok": True, "done": action["op"] == "submit"}

    with _Bridge(project) as bridge:
        for name, args in [
            ("unregistered", {"op": "list"}),
            ("project", {"op": "not_an_op"}),
            ("project", {"op": "edit", "unrecognized": "bad"}),
            ("project", {"op": "submit"}),
            ("project", {"op": "test"}),
        ]:
            bridge.rpc("tools/call", {"name": name, "arguments": args})
        assert processed == [{"op": "submit"}]
        assert bridge.done.is_set()

    def failed(_):
        raise RuntimeError("private info")

    with _Bridge(failed) as bridge:
        info = bridge.rpc(
            "tools/call", {"name": "project", "arguments": {"op": "test"}}
        )
        assert bridge.failure == "project callback failure: RuntimeError"
        assert "private info" not in str(info)


@pytest.mark.parametrize(
    "base,key",
    [
        ("https://example.invalid:443/v1", "local"),
        ("http://localhost:10000/v1", "hf_example_value"),
        ("http://localhost:10000/v1", "fbt_example_value"),
        ("http://user@127.0.0.1:10000/v1", "local"),
    ],
)
def test_rejects_external_destinations_and_real_key_formats(base, key, tmp_path):
    with pytest.raises(ValueError):
        run_agent("pi", MODEL, PROMPT, base, key, lambda _: None, tmp_path)


def test_redaction(tmp_path):
    from atlas.harness import _record

    out = b'{"type":"message_update","assistantMessageEvent":{"type":"thinking_delta","delta":"hidden"}}\n'
    out += b'{"type":"message_end","message":{"content":[{"type":"thinking","thinking":"hidden"},{"type":"text","text":"visible"}],"reasoning_content":"hidden","extra":"dummy-123"}}\n'
    events, failed = _record(out, b"warning dummy-123", tmp_path, ("dummy-123",))
    assert not failed
    info = (tmp_path / events).read_text()
    assert "visible" in info
    assert "hidden" not in info
    assert "dummy-123" not in info
    assert "dummy-123" not in (tmp_path / "harness.stderr").read_text()


def test_isolation(tmp_path):
    import os
    import socket
    import subprocess
    import sys

    from atlas.harness import ASSETS

    private = tmp_path / "sibling.txt"
    private.write_text("no access")
    home = tmp_path / "home"
    home.mkdir()
    code = """
from pathlib import Path
import socket, subprocess, sys
Path('allowed.txt').write_text('ok')
for op in (
    lambda: Path('../sibling.txt').read_text(),
    lambda: Path('../other.txt').write_text('bad'),
    lambda: subprocess.run(['/usr/bin/true'], check=True),
    lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM),
    lambda: socket.create_connection(('127.0.0.1',int(sys.argv[1])), timeout=1),
):
    try:
        op()
    except PermissionError:
        continue
    raise AssertionError('host operation allowed unexpectedly')
"""
    with socket.socket() as denied:
        denied.bind(("127.0.0.1", 0))
        denied.listen()
        port = denied.getsockname()[1]
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                str(ASSETS / "isolate.py"),
                str(home),
                "12345" if port != 12345 else "12346",
                "/usr/bin/python3",
                "-I",
                "-S",
                "-c",
                code,
                str(port),
            ],
            cwd=home,
            env={"HOME": str(home), "PATH": os.defpath},
            check=True,
            timeout=10,
        )
    assert (home / "allowed.txt").read_text() == "ok"
    assert private.read_text() == "no access" and not (tmp_path / "other.txt").exists()
