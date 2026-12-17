"""Run Pi or OpenCode with just one external capability: a project action.

No Hub credential, private checkout, host shell, plugin registry, or native
agent tools are exposed. Each episode runs in its own temporary home. Local
inference calls must terminate at the supplied, separately metered proxy.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ASSETS = Path(__file__).resolve().with_name("harness_assets")
TOOL = {
    "name": "project",
    "description": (
        "Work on the isolated project. list shows files. read takes a relative path. "
        "write replaces a source file with content. edit replaces a unique, exact old "
        "string with content at path. test runs the public tests. submit ends the episode. "
        "Use only the fields needed for the action. Submit once when finished."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "op": {
                "type": "string",
                "enum": ["list", "read", "write", "edit", "test", "submit"],
            },
            "path": {"type": "string", "description": "Relative project file path."},
            "content": {
                "type": "string",
                "description": "Replacement text, preserving whitespace.",
            },
            "old": {
                "type": "string",
                "description": "Unique text to replace in an edit.",
            },
        },
        "required": ["op"],
        "additionalProperties": False,
    },
}


class _Bridge(ThreadingHTTPServer):
    """Minimal stateless, streamable HTTP MCP server shared by both harnesses."""

    def __init__(self, project):
        self.capability = secrets.token_urlsafe(32)
        self.project = project
        self.lock = threading.Lock()
        self.calls = 0
        self.done = threading.Event()
        self.failure = None
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_port}/mcp"

    def rpc(self, method, params):
        if method == "initialize":
            return {
                "protocolVersion": params.get("protocolVersion", "2025-03-26"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "atlas", "version": "1.0.0"},
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [TOOL]}
        if method == "tools/call":
            action = params.get("arguments")
            with self.lock:
                if self.done.is_set() or self.failure:
                    text = "Episode has ended."
                elif not _valid(params.get("name"), action):
                    text = "Invalid action. Use list, read, edit, write, test or submit and string arguments."
                else:
                    try:
                        self.calls += 1
                        result = self.project(dict(action))
                        text = str(result["output"])
                        if result.get("done"):
                            self.done.set()
                    except Exception as exc:  # noqa: BLE001 - a callback is an external failure boundary
                        self.failure = "project callback failure: " + type(exc).__name__
                        text = "Project backend unavailable."
                return {"content": [{"type": "text", "text": text}]}
        return None


def _valid(name, action):
    schema = TOOL["inputSchema"]["properties"]
    return (
        name == "project"
        and isinstance(action, dict)
        and action.get("op") in schema["op"]["enum"]
        and all(k in schema and isinstance(v, str) for k, v in action.items())
    )


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args, **kwargs):
        pass

    def _reply(self, code, data=None):
        body = b"" if data is None else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        self._reply(405)

    def do_DELETE(self):
        self._reply(405)

    def do_POST(self):
        if self.path != "/mcp" or not hmac.compare_digest(
            self.headers.get("Authorization", "").encode(),
            ("Bearer " + self.server.capability).encode(),
        ):
            return self._reply(403)
        try:
            self.connection.settimeout(20)
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 2**20:
                return self._reply(413)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict) or body.get("jsonrpc") != "2.0":
                return self._reply(400)
            if "id" not in body:
                return self._reply(202)
            result = self.server.rpc(body.get("method"), body.get("params") or {})
            message = {"jsonrpc": "2.0", "id": body["id"]}
            if result is None:
                message["error"] = {"code": -32601, "message": "Unknown method"}
            else:
                message["result"] = result
            self._reply(200, message)
        except (AttributeError, ValueError, OSError):
            self._reply(400)


def _config(home, harness, model, base_url, api_key, server):
    for path in ("work", "cache", "tmp", "config", "data", "state"):
        (home / path).mkdir(mode=0o700)
    env = {
        "HOME": str(home),
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_DATA_HOME": str(home / "data"),
        "XDG_STATE_HOME": str(home / "state"),
        "TMPDIR": str(home / "tmp"),
        "LANG": "C.UTF-8",
        "TERM": "dumb",
        "NO_COLOR": "1",
        "DO_NOT_TRACK": "1",
        "CI": "1",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    exe = shutil.which(harness, path=env["PATH"])
    if not exe:
        raise FileNotFoundError(harness)
    exe = str(Path(exe).resolve())
    if harness == "pi":
        config = home / "pi"
        config.mkdir(mode=0o700)
        env.update(
            PI_OFFLINE="1",
            PI_CODING_AGENT_DIR=str(config),
            ATLAS_URL=server.url,
            ATLAS_CAPABILITY=server.capability,
            ATLAS_TOOL=json.dumps(TOOL),
            ATLAS_API_KEY=api_key,
        )
        info = {
            "api": "openai-completions",
            "baseUrl": base_url,
            "apiKey": "$ATLAS_API_KEY",
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": False,
                "supportsReasoningEffort": False,
                "supportsUsageInStreaming": True,
                "maxTokensField": "max_tokens",
            },
            "models": [
                {
                    "id": model,
                    "name": model,
                    "input": ["text"],
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                    "reasoning": False,
                }
            ],
        }
        (config / "models.json").write_text(json.dumps({"providers": {"atlas": info}}))
        (config / "settings.json").write_text(
            json.dumps({"retry": {"enabled": False}, "compaction": {"enabled": False}})
        )
        extension = home / "project.js"
        shutil.copyfile(ASSETS / "project.js", extension)
        node = shutil.which("node", path=env["PATH"])
        if not node:
            raise FileNotFoundError("node")
        cmd = [
            node,
            exe,
            "--offline",
            "--print",
            "--mode",
            "json",
            "--no-session",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--no-mcp",
            "--no-context-files",
            "--no-approve",
            "--no-builtin-tools",
            "--extension",
            str(extension),
            "--tools",
            "atlas_project",
            "--provider",
            "atlas",
            "--model",
            model,
        ]
    else:
        for flag in (
            "MODELS_FETCH",
            "AUTOUPDATE",
            "DEFAULT_PLUGINS",
            "LSP_DOWNLOAD",
            "AUTOCOMPACT",
            "PROJECT_CONFIG",
            "EXTERNAL_SKILLS",
            "CLAUDE_CODE",
            "CLAUDE_CODE_PROMPT",
            "CLAUDE_CODE_SKILLS",
            "FFF",
            "CHANNEL_DB",
        ):
            env["OPENCODE_DISABLE_" + flag] = "1"
        env.update(
            OPENCODE_EXPERIMENTAL_DISABLE_FILEWATCHER="1", BUN_CONFIG_NO_INSTALL="1"
        )
        selector = "atlas/" + model
        info = {
            "enabled_providers": ["atlas"],
            "model": selector,
            "small_model": selector,
            "provider": {
                "atlas": {
                    "name": "Atlas",
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {"baseURL": base_url, "apiKey": api_key},
                    "models": {
                        model: {
                            "name": model,
                            "tool_call": True,
                            "reasoning": False,
                            "limit": {"context": 131072, "output": 32768},
                        }
                    },
                }
            },
            "permission": {"*": "deny", "atlas_project": "allow"},
            "mcp": {
                "atlas": {
                    "type": "remote",
                    "url": server.url,
                    "enabled": True,
                    "oauth": False,
                    "headers": {"Authorization": "Bearer " + server.capability},
                    "timeout": 600000,
                }
            },
            "agent": {
                name: {"disable": True} for name in ("title", "summary", "compaction")
            },
            "share": "disabled",
            "autoupdate": False,
            "snapshot": False,
            "lsp": False,
            "formatter": False,
            "compaction": {"auto": False, "prune": False},
        }
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(info)
        cmd = [
            exe,
            "run",
            "--pure",
            "--format",
            "json",
            "--title",
            "Atlas repair",
            "--model",
            selector,
        ]
    ports = f"{urlsplit(base_url).port},{server.server_port}"
    return [
        sys.executable,
        "-I",
        "-S",
        str(ASSETS / "isolate.py"),
        str(home),
        ports,
        *cmd,
    ], env


def _record(out, err, logdir, tokens):
    """Persist native events locally with credentials and thinking blocks removed."""

    def clean(s):
        for token in tokens:
            s = s.replace(token, "[redacted]")
        return s

    def remove_thinking(obj):
        if isinstance(obj, list):
            return [remove_thinking(x) for x in obj if not private(x)]
        if isinstance(obj, dict):
            return {
                k: remove_thinking(v)
                for k, v in obj.items()
                if k
                not in (
                    "reasoning",
                    "reasoning_content",
                    "thinking",
                    "thoughtSignature",
                )
                and not private(v)
            }
        return obj

    def private(obj):
        return isinstance(obj, dict) and str(obj.get("type", "")).startswith(
            ("thinking", "reasoning")
        )

    event_file = logdir / "harness.jsonl"
    error_file = logdir / "harness.stderr"
    failed = False
    with event_file.open("w", encoding="utf-8") as dst:
        os.fchmod(dst.fileno(), 0o600)
        for line in out.decode(errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if (
                not isinstance(ev, dict)
                or private(ev)
                or private(ev.get("assistantMessageEvent"))
            ):
                continue
            message = ev.get("message")
            failed |= ev.get("type") == "error" or (
                isinstance(message, dict)
                and message.get("stopReason") in ("error", "aborted")
            )
            dst.write(clean(json.dumps(remove_thinking(ev))) + "\n")
    with error_file.open("w", encoding="utf-8") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(clean(err.decode(errors="replace")))
    return event_file.name, failed


def run_agent(
    harness: str,
    model: str,
    prompt: str,
    base_url: str,
    api_key: str,
    project: Callable[[dict], dict],
    logdir: Path,
    timeout: float = 600,
) -> dict:
    """Run a single episode against a loopback-only model proxy."""
    if harness not in ("pi", "opencode"):
        raise ValueError("unknown harness")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model):
        raise ValueError("expected a Hub model repository ID")
    url = urlsplit(base_url)
    if (
        url.scheme != "http"
        or url.hostname not in ("127.0.0.1", "localhost")
        or not url.port
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError("expected an HTTP loopback model proxy with an explicit port")
    if not re.fullmatch(r"[a-zA-Z0-9._~+/=-]{1,512}", api_key) or api_key.startswith(
        ("hf_", "fbt_")
    ):
        raise ValueError("supply only a local per-run proxy key")
    if not 0 < timeout < float("inf"):
        raise ValueError("timeout must be positive")
    logdir = Path(logdir)
    logdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    started = time.monotonic()
    with (
        _Bridge(project) as bridge,
        tempfile.TemporaryDirectory(prefix="atlas-cli-", dir="/tmp") as tmp,
    ):
        thread = threading.Thread(
            target=bridge.serve_forever, args=(0.05,), daemon=True
        )
        thread.start()
        deadline = started + timeout
        home = Path(tmp)
        out, err = b"", b""
        rc = None
        timed_out = False
        failure = None
        try:
            command, env = _config(
                home, harness, model, base_url.rstrip("/"), api_key, bridge
            )
            with subprocess.Popen(
                command,
                env=env,
                cwd=home / "work",
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            ) as proc:
                data = prompt.encode()
                while True:
                    try:
                        out, err = proc.communicate(
                            data,
                            timeout=min(0.25, max(0.01, deadline - time.monotonic())),
                        )
                        break
                    except subprocess.TimeoutExpired:
                        data = None
                        timed_out = time.monotonic() >= deadline
                        if timed_out or bridge.failure:
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            out, err = proc.communicate()
                            break
                rc = proc.returncode
        except OSError as exc:
            failure = "launcher error: " + type(exc).__name__
        finally:
            bridge.shutdown()
            thread.join()
        events, failed = _record(out, err, logdir, (api_key, bridge.capability))
        if bridge.done.is_set():
            status, error = "submitted", None
        elif timed_out:
            status, error = "timeout", "harness timeout"
        elif rc != 0 or failed or bridge.failure or failure:
            status = "infrastructure_error"
            error = (
                bridge.failure
                or failure
                or ("harness error event" if failed else f"exit code {rc}")
            )
        else:
            status, error = "finished_without_submit", None
        return {
            "success": bridge.done.is_set(),
            "submitted": bridge.done.is_set(),
            "status": status,
            "error": error,
            "returncode": rc,
            "elapsed_s": round(time.monotonic() - started, 3),
            "tool_calls": bridge.calls,
            "events": events,
        }
