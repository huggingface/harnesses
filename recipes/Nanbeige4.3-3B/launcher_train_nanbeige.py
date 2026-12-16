# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "trl==1.20.0",
#     "transformers[kernels]==5.25.1",
#     "vllm==0.35.0",
#     "openenv @ git+https://github.com/huggingface/OpenEnv.git@d217bc8760a5e1cc2ad6f09116a385f931fc665d",
#     "harbor==0.25.0",
#     "huggingface_hub==2.6.0",
#     "peft>=0.18.0",
#     "datasets>=4.7.0",
#     "trackio",
#     "sentencepiece",
#     "safeagents @ git+https://github.com/huggingface/safeagents.git@5e683fa27cb4f566233b2dec767be47f4ce353bf",
#     "atif-scan==0.8.15",
#     "rich",
# ]
# ///

"""Run Nanbeige on eight H200s. Six GPUs serve pi rollouts and two train the LoRA.

The HF Job stages the model and tasks on local disk, runs four Harbor servers,
checks the tool parser and starts the DDP trainer. Use eval_hf_jobs.sh to evaluate
a saved checkpoint in a separate job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

DEFAULT_MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
DEFAULT_MODEL_REVISION = "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"
DEFAULT_UT_REVISION = "bcf9795872190c41f407e20f54dbb053e0b2c298"
OPENENV_REVISION = "d217bc8760a5e1cc2ad6f09116a385f931fc665d"

_children: list[subprocess.Popen] = []
_stopping = threading.Event()


def _spawn(cmd: list[str], log_path: pathlib.Path | None, env: dict[str, str] | None = None) -> subprocess.Popen:
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        stdout=open(log_path, "w", encoding="utf-8") if log_path is not None else None,
        stderr=subprocess.STDOUT,
        env={**os.environ, **(env or {})},
        start_new_session=True,
    )
    _children.append(proc)
    print(f"[launcher] pid={proc.pid} {' '.join(cmd[:4])} ... -> {log_path}", flush=True)
    return proc


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def _cleanup() -> None:
    _stopping.set()
    for proc in reversed(list(_children)):
        _stop_process(proc)


def _handle_signal(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def _http_ok(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, OSError):
        return False


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_json_has(url: str, key: str, timeout: float = 15.0) -> bool:
    try:
        return key in _http_json(url, timeout=timeout)
    except Exception:
        return False


def _published_url(log: pathlib.Path, capture_port: int) -> str | None:
    if not log.exists():
        return None
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(encoding="utf-8", errors="replace"))
    found = re.findall(rf"capture\s+:{capture_port}\s+->\s+(https://\S+)", text)
    return found[-1].rstrip(".,") if found else None


def wait_for_public_proxy(
    log: pathlib.Path, capture_port: int, deadline_s: float = 360.0, proc: subprocess.Popen | None = None
) -> str:
    started = time.monotonic()
    url: str | None = None
    while time.monotonic() - started < deadline_s and (proc is None or proc.poll() is None):
        latest = _published_url(log, capture_port)
        if latest and latest != url:
            url = latest
            print(f"[launcher] capture :{capture_port} published {url}; verifying /health", flush=True)
        if url and _http_json_has(f"{url}/health", "status"):
            print(f"[launcher] capture :{capture_port} reachable at {url}", flush=True)
            return url
        time.sleep(5)
    tail = log.read_text(encoding="utf-8", errors="replace")[-1500:] if log.exists() else "(no log)"
    raise RuntimeError(f"capture :{capture_port} never became reachable in {deadline_s:.0f}s\n{tail}")


def _venv_bin(name: str) -> str:
    cand = pathlib.Path(sys.executable).parent / name
    return str(cand) if cand.is_file() else (shutil.which(name) or name)


def start_harbor_server(
    *,
    dataset_dir: str,
    server_port: int,
    capture_port: int,
    expose: str,
    max_model_len: int,
    max_output_tokens: int,
    max_concurrent_envs: int,
    trials_dir: pathlib.Path,
    log: pathlib.Path,
) -> tuple[subprocess.Popen, str, str]:
    """Start one OpenEnv Harbor server with automatic Cloudflare -> Gradio fallback."""
    tries = [expose, expose, "gradio"] if expose == "cloudflare" else [expose]
    active_expose = expose
    for attempt, mode in enumerate(tries):
        active_expose = mode
        cmd = [
            _venv_bin("openenv"),
            "harbor",
            "serve",
            "--dataset",
            dataset_dir,
            "--port",
            str(server_port),
            "--capture-port",
            str(capture_port),
            "--expose",
            mode,
            "--max-output-tokens",
            str(max_output_tokens),
        ]
        trials_dir.mkdir(parents=True, exist_ok=True)
        proc = _spawn(
            cmd,
            log,
            env={
                "MAX_CONCURRENT_ENVS": str(max_concurrent_envs),
                "OPENENV_HARBOR_TRIALS_DIR": str(trials_dir.resolve()),
                "OPENENV_MAX_MODEL_LEN": str(max_model_len),
                "HARBOR_SANDBOX_THREADS": "256",
            },
        )
        try:
            url = wait_for_public_proxy(log, capture_port, proc=proc)
            return proc, url, active_expose
        except RuntimeError as exc:
            if attempt == len(tries) - 1:
                raise
            print(
                f"[launcher] harbor :{server_port} tunnel try {attempt + 1}/{len(tries)} failed ({mode}): {str(exc).splitlines()[0]}",
                flush=True,
            )
            _stop_process(proc)
            if proc in _children:
                _children.remove(proc)
            time.sleep(12)
    raise AssertionError("unreachable")


def supervise_tunnels(
    server_specs: list[dict[str, Any]],
    *,
    dataset_dir: str,
    max_model_len: int,
    max_output_tokens: int,
    max_concurrent_envs: int,
    interval_s: float = 60.0,
) -> None:
    if interval_s <= 0:
        return
    failures = {s["server_port"]: 0 for s in server_specs}
    while not _stopping.wait(interval_s):
        for s in server_specs:
            sp = s["server_port"]
            cp = s["capture_port"]
            log = s["log"]
            proc = s["proc"]
            alive = proc is not None and proc.poll() is None
            url = _published_url(log, cp) if alive else None
            healthy = bool(alive and url and _http_json_has(f"{url}/health", "status", timeout=10.0))
            if healthy:
                failures[sp] = 0
                continue
            failures[sp] += 1
            print(
                f"[launcher] tunnel probe failed ({failures[sp]}/2) for harbor :{sp} ({url or 'no url'})", flush=True
            )
            if alive and failures[sp] < 2:
                continue
            print(f"[launcher] restarting harbor :{sp} (capture :{cp})", flush=True)
            if proc is not None:
                _stop_process(proc)
                if proc in _children:
                    _children.remove(proc)
            if _stopping.is_set():
                return
            try:
                new_proc, new_url, new_expose = start_harbor_server(
                    dataset_dir=dataset_dir,
                    server_port=sp,
                    capture_port=cp,
                    expose=s["expose"],
                    max_model_len=max_model_len,
                    max_output_tokens=max_output_tokens,
                    max_concurrent_envs=max_concurrent_envs,
                    trials_dir=s["trials_dir"],
                    log=log,
                )
                s["proc"] = new_proc
                s["public_url"] = new_url
                s["expose"] = new_expose
                failures[sp] = 0
            except Exception as exc:
                print(f"[launcher] WARNING harbor :{sp} restart failed: {exc}", flush=True)


def write_patched(path: pathlib.Path, text: str) -> None:
    if path.read_text(encoding="utf-8") == text:
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def apply_runtime_patches(
    *,
    harness: str,
    max_model_len: int,
    max_output_tokens: int,
    thinking: bool,
    disable_pi_compaction: bool = False,
) -> None:
    """Apply idempotent HF Sandbox, pi and Debian compatibility fixes."""
    os.environ["OPENENV_HARBOR_ROLLOUT_TIMEOUT_S"] = "21600"
    if not thinking:
        os.environ["OPENENV_CAPTURE_RESPONSES_THINKING"] = "off"

    # 1. Harbor tar_transfer: --no-same-owner (HF Sandboxes refuse chown)
    import harbor.environments.tar_transfer as tar_transfer

    p = pathlib.Path(tar_transfer.__file__)
    txt = p.read_text(encoding="utf-8")
    if "--no-same-owner" not in txt:
        write_patched(p, txt.replace("tar -xzf ", "tar --no-same-owner -xzf "))

    # 2. Harbor startup & agent setup timeouts (15m sandbox start, 20m agent setup)
    import harbor.agents.base as agents_base
    import harbor.environments.hf_sandbox as hf_sandbox

    for mod, old, new in (
        (
            hf_sandbox,
            "            forward_hf_token=self._forward_hf_token,\n        )\n",
            "            forward_hf_token=self._forward_hf_token,\n            start_timeout=900.0,\n        )\n",
        ),
        (
            agents_base,
            "DEFAULT_SETUP_TIMEOUT_SEC: ClassVar[float] = 360.0\n",
            "DEFAULT_SETUP_TIMEOUT_SEC: ClassVar[float] = 1200.0\n",
        ),
    ):
        mp = pathlib.Path(mod.__file__)
        mt = mp.read_text(encoding="utf-8")
        if new not in mt and old in mt:
            write_patched(mp, mt.replace(old, new, 1))

    # 3. Harbor apt IPv4 force + retries + Debian bullseye/buster archive.debian.org fallback
    import harbor.agents.installed.base as inst_base

    bp = pathlib.Path(inst_base.__file__)
    bt = bp.read_text(encoding="utf-8")
    old_apt = 'command = f"apt-get update && apt-get install -y {package_args}"'
    if "archive.debian.org" not in bt and old_apt in bt:
        apt = "apt-get -o Acquire::ForceIPv4=true -o Acquire::Retries=5"
        apt_arch = "apt-get -o Acquire::ForceIPv4=true -o Acquire::Retries=5 -o Acquire::Check-Valid-Until=false"
        new_apt = (
            "command = (\n"
            f'            f"({apt} update && {apt} install -y {{package_args}}) || "\n'
            '            "(sed -i \'s|deb.debian.org/debian-security|archive.debian.org/debian-security|g; "\n'
            '            "s|security.debian.org/debian-security|archive.debian.org/debian-security|g; "\n'
            '            "s|deb.debian.org/debian|archive.debian.org/debian|g; "\n'
            '            "/bullseye-updates/d; /buster-updates/d\' /etc/apt/sources.list /etc/apt/sources.list.d/*.list 2>/dev/null || true; "\n'
            f'            f"{apt_arch} update && {apt_arch} install -y {{package_args}})"\n'
            "        )"
        )
        write_patched(bp, bt.replace(old_apt, new_apt, 1))

    # 4. Pi install: skip if preinstalled + MiMo hosts.preblock & ca-certificates guard
    if harness == "pi":
        import harbor.agents.installed.pi as pi_mod

        pp = pathlib.Path(pi_mod.__file__)
        pt = pp.read_text(encoding="utf-8")
        old_deps = '        await self.ensure_system_dependencies(environment, ("curl",))\n'
        new_deps = (
            '        await self.exec_as_root(environment, command="[ ! -f /var/lib/mimo/hosts.preblock ] || cp /var/lib/mimo/hosts.preblock /etc/hosts")\n'
            '        await self.ensure_system_dependencies(environment, ("curl",))\n'
            '        await self.exec_as_root(environment, command="[ -s /etc/ssl/certs/ca-certificates.crt ] || '
            '(apt-get -o Acquire::ForceIPv4=true update -qq && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::ForceIPv4=true install -y -qq ca-certificates >/dev/null) || true")\n'
        )
        if "/var/lib/mimo/hosts.preblock" not in pt and old_deps in pt:
            pt = pt.replace(old_deps, new_deps, 1)
        old_end = '                "pi --version"\n            ),\n        )\n'
        new_end = (
            old_end + '        await self.exec_as_root(environment, command="[ ! -f /var/lib/mimo/blocklist ] || '
            "grep -q '^# mimo answer-leak blocklist' /etc/hosts 2>/dev/null || cat /var/lib/mimo/blocklist >> /etc/hosts\")\n"
        )
        if "/var/lib/mimo/blocklist" not in pt and old_end in pt:
            pt = pt.replace(old_end, new_end, 1)
        anchor = "    async def install(self, environment: BaseEnvironment) -> None:\n"
        skip = (
            "        try:\n"
            "            await self.exec_as_agent(environment, command=self.get_version_command())\n"
            "            return\n"
            "        except RuntimeError:\n"
            "            pass\n"
        )
        if "return\n        except RuntimeError:" not in pt and anchor in pt:
            pt = pt.replace(anchor, anchor + skip, 1)
        write_patched(pp, pt)

        # 5. Patch OpenEnv build_models_json for Nanbeige4.3-3B preserve_thinking + contextWindow + maxTokens
        #    and optionally disable Pi auto-compaction in training to prevent 55k-token rollout forks.
        import openenv.harbor.install_fixes as install_fixes

        ifp = pathlib.Path(install_fixes.__file__)
        ift = ifp.read_text(encoding="utf-8")
        compat_block = (
            f'"contextWindow": {int(max_model_len)}, "maxTokens": max_tokens, "reasoning": {bool(thinking)!r}, '
            '"compat": {"supportsDeveloperRole": False, "supportsReasoningEffort": False, '
            '"requiresReasoningContentOnAssistantMessages": True}'
            if thinking
            else f'"contextWindow": {int(max_model_len)}, "maxTokens": max_tokens, "reasoning": False'
        )
        old_models = '"models": [{"id": model, "maxTokens": max_tokens}],'
        new_models = f'"models": [{{"id": model, {compat_block}}}],'
        if "requiresReasoningContentOnAssistantMessages" not in ift and old_models in ift:
            ift = ift.replace(old_models, new_models, 1)
        if disable_pi_compaction:
            old_write = "command=f\"mkdir -p ~/.pi/agent && printf '%s' {payload} > {MODELS_JSON}\","
            new_write = (
                "command=(f\"mkdir -p ~/.pi/agent && printf '%s' {payload} > {MODELS_JSON} && \""
                ' + \'printf "%s" "{\\\\"compaction\\\\":{\\\\"enabled\\\\":false}}" > ~/.pi/agent/settings.json\'),'
            )
            if "settings.json" not in ift and old_write in ift:
                ift = ift.replace(old_write, new_write, 1)
        write_patched(ifp, ift)


def ensure_cloudflared(data_root: pathlib.Path) -> None:
    if shutil.which("cloudflared") is not None:
        return
    binary = pathlib.Path("bin/cloudflared").resolve()
    binary.parent.mkdir(parents=True, exist_ok=True)
    cached = data_root / "bin" / "cloudflared"
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        partial = cached.with_name(f"cloudflared.partial-{os.getpid()}")
        urllib.request.urlretrieve(
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
            partial,
        )
        os.replace(partial, cached)
    shutil.copy(cached, binary)
    binary.chmod(0o755)
    os.environ["PATH"] = f"{binary.parent}{os.pathsep}{os.environ['PATH']}"


def wait_for_vllm(url: str, proc: subprocess.Popen, log: pathlib.Path, deadline_s: float = 1500.0) -> None:
    started = time.monotonic()
    while time.monotonic() - started < deadline_s:
        if proc.poll() is not None:
            tail = log.read_text(encoding="utf-8", errors="replace")[-2500:] if log.exists() else "(no log)"
            raise RuntimeError(f"vLLM exited {proc.returncode} before serving:\n{tail}")
        if _http_ok(f"{url}/health"):
            print(f"[launcher] vLLM ready at {url}", flush=True)
            return
        time.sleep(5)
    raise RuntimeError(f"vLLM did not become ready in {deadline_s:.0f}s")


def probe_vllm_nanbeige(vllm_url: str, model_name: str, *, thinking: bool) -> None:
    """Verify vLLM serves Nanbeige4.3-3B with BOTH parsed reasoning_content and XML tool_calls."""
    resp = _http_json(
        f"{vllm_url}/v1/chat/completions",
        payload={
            "model": model_name,
            "messages": [{"role": "user", "content": "Run `pwd` using the bash tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "Run a shell command",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"],
                        },
                    },
                }
            ],
            "max_tokens": 1024 if thinking else 128,
            "temperature": 0.0,
        },
        timeout=120.0,
    )
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    tcalls = msg.get("tool_calls") or []
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    print(
        f"[launcher] vLLM Nanbeige probe: tool_calls={len(tcalls)} "
        f"reasoning_len={len(str(reasoning))} content_len={len(str(msg.get('content') or ''))}",
        flush=True,
    )
    if not tcalls:
        raise RuntimeError(
            f"vLLM Nanbeige probe returned 0 parsed tool_calls (check --tool-call-parser qwen3_coder): {msg}"
        )
    if thinking and not reasoning:
        print("[launcher] WARNING: vLLM probe returned empty reasoning_content with thinking enabled", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        allow_abbrev=False, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scripts", default="/outputs/nanbeige43/train", help="Bucket folder holding helper scripts")
    p.add_argument("--data-root", default="/outputs")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    p.add_argument("--serve-dir", default="/tmp/Nanbeige4.3-3B")
    p.add_argument("--harness", default="pi")
    p.add_argument("--sandbox", default="hf-sandbox")
    p.add_argument("--expose", choices=("cloudflare", "gradio"), default="cloudflare")
    p.add_argument("--num-harbor-servers", type=int, default=4)
    p.add_argument("--server-port", type=int, default=8200)
    p.add_argument("--capture-port", type=int, default=8300)
    p.add_argument("--vllm-port", type=int, default=8000)
    p.add_argument("--vllm-devices", default="0,1,2,3,4,5", help="Comma-separated GPUs for vLLM DP replicas")
    p.add_argument("--train-devices", default="6,7", help="Comma-separated GPUs for trainer (1 GPU or torchrun DDP)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--kv-cache-dtype", default="auto", help="Keep auto for BF16 on this checkpoint")
    p.add_argument("--max-model-len", type=int, default=98304)
    p.add_argument("--max-output-tokens", type=int, default=20480)
    p.add_argument(
        "--disable-pi-compaction",
        action="store_true",
        help="Disable Pi auto-compaction in training to stop rollout forks",
    )
    p.add_argument("--max-inflight", type=int, default=192)
    p.add_argument("--max-lora-rank", type=int, default=32)
    p.add_argument("--max-loras", type=int, default=18)
    p.add_argument("--enable-vllm-lora", action="store_true", help="Enable vLLM runtime LoRA (single-GPU DP=1 only)")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--tunnel-check-s", type=float, default=60.0)
    p.add_argument("--run-name", default="")
    p.add_argument("--dry-run", action="store_true", help="Print resolved 8xH200 plan and exit")
    return p


def build_vllm_env(vllm_gpus: list[str], *, enable_vllm_lora: bool) -> dict[str, str]:
    """Build vLLM subprocess env. Never set VLLM_ALLOW_RUNTIME_LORA_UPDATING with DP>1 (api_server_count>1)."""
    env = {
        "CUDA_VISIBLE_DEVICES": ",".join(vllm_gpus),
        "VLLM_SERVER_DEV_MODE": "1",
        # Prevent DP workers and API servers from each spawning 64 OpenBLAS/OMP threads and hitting cgroup pids.max
        "OPENBLAS_NUM_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if enable_vllm_lora and len(vllm_gpus) == 1:
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
    return env


def main(argv: list[str] | None = None) -> None:
    args, forwarded = build_arg_parser().parse_known_args(argv)
    vllm_gpus = [d.strip() for d in args.vllm_devices.split(",") if d.strip()]
    train_gpus = [d.strip() for d in args.train_devices.split(",") if d.strip()]
    dp_size = len(vllm_gpus)
    thinking = not args.no_thinking

    plan = {
        "model": f"{args.model}@{args.model_revision[:10]}",
        "dataset": f"harness-hub/UltraTerminal[hard]@{DEFAULT_UT_REVISION} (train_tasks.txt)",
        "vllm_devices": vllm_gpus,
        "vllm_dp_size": dp_size,
        "vllm_kv_cache_dtype": args.kv_cache_dtype,
        "train_devices": train_gpus,
        "train_world_size": len(train_gpus),
        "num_harbor_servers": args.num_harbor_servers,
        "harness": args.harness,
        "thinking": thinking,
        "preserve_thinking": thinking,
        "disable_pi_compaction": bool(args.disable_pi_compaction),
        "max_model_len": args.max_model_len,
        "max_output_tokens": args.max_output_tokens,
        "max_inflight": args.max_inflight,
        "forwarded_train_args": forwarded,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    data_root = pathlib.Path(args.data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Missing output bucket mount at {data_root}")
    run_name = args.run_name or "Nanbeige4.3-3B-pi"
    output_dir = data_root / "runs" / run_name
    if "--resume-from-checkpoint" in forwarded:
        resume = pathlib.Path(forwarded[forwarded.index("--resume-from-checkpoint") + 1])
        if not (resume / "trainer_state.json").is_file():
            raise FileNotFoundError(f"Missing trainer state at {resume}")
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Set RUN_NAME to a new name or resume a checkpoint in {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    scripts_dir = pathlib.Path(args.scripts)
    job_id = os.environ.get("HF_JOB_ID") or os.environ.get("JOB_ID") or "local"
    logs = data_root / "logs" / job_id
    logs.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRACKIO_DIR", str(data_root / "trackio" / job_id))

    # Verify GPU count
    needed_gpus = len(set(vllm_gpus) | set(train_gpus))
    visible = [
        ln.strip()
        for ln in subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.splitlines()
        if ln.strip()
    ]
    if len(visible) < needed_gpus:
        raise RuntimeError(f"Needs {needed_gpus} GPUs (vllm={vllm_gpus}, train={train_gpus}) but sees {len(visible)}")

    _spawn(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
            "--format=csv",
            "-l",
            "30",
        ],
        logs / "gpu.csv",
    )

    if args.expose == "cloudflare":
        ensure_cloudflared(data_root)

    apply_runtime_patches(
        harness=args.harness,
        max_model_len=args.max_model_len,
        max_output_tokens=args.max_output_tokens,
        thinking=thinking,
        disable_pi_compaction=bool(args.disable_pi_compaction),
    )

    # 1. Prepare patched local Nanbeige4.3-3B copy on NVMe
    serve_dir = pathlib.Path(args.serve_dir)
    if not (serve_dir / ".nanbeige43_prepared").is_file():
        subprocess.run(
            [
                sys.executable,
                str(scripts_dir / "prepare_model.py"),
                "--model",
                args.model,
                "--revision",
                args.model_revision,
                "--out",
                str(serve_dir),
            ],
            check=True,
        )

    # 2. Cache the pinned dataset and schedule together. Invalidate if either input changes.
    key = hashlib.sha256()
    for name in ("prepare_data.py", "train_tasks.txt"):
        key.update((scripts_dir / name).read_bytes())
    archive = data_root / "task-archives" / f"nanbeige-{key.hexdigest()[:16]}.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    tasks_dir = pathlib.Path("/tmp/ultraterminal-hard-staged")
    tasks_dir.mkdir(exist_ok=False)
    if archive.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(tasks_dir, filter="data")
    else:
        subprocess.run([sys.executable, str(scripts_dir / "prepare_data.py"), "--out", str(tasks_dir)], check=True)
        partial = archive.with_name(f"{archive.name}.{uuid.uuid4().hex}.partial")
        with tarfile.open(partial, "w:gz") as tar:
            tar.add(tasks_dir, arcname=".")
        os.replace(partial, archive)

    manifest = json.loads((tasks_dir / "manifest.json").read_text())
    if manifest["revision"] != DEFAULT_UT_REVISION:
        raise ValueError("Unexpected UltraTerminal revision")
    n_tasks = manifest["n_tasks"]
    print(f"[launcher] {n_tasks} tasks in {tasks_dir}", flush=True)

    # 3. Clone OpenEnv envs/ checkout on local NVMe (needed for `harbor_env.harness`)
    openenv_src = pathlib.Path("/tmp/openenv-src")
    if not (openenv_src / "envs").is_dir():
        subprocess.run(["git", "init", "--quiet", str(openenv_src)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(openenv_src),
                "fetch",
                "--depth=1",
                "https://github.com/huggingface/OpenEnv.git",
                OPENENV_REVISION,
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(openenv_src), "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
    env_path = str(openenv_src / "envs")
    if os.environ.get("PYTHONPATH"):
        env_path += os.pathsep + os.environ["PYTHONPATH"]

    # 4. Start N local OpenEnv Harbor servers (default 4 on 8xH200 -> <=56 sessions per proxy)
    n_servers = max(1, int(args.num_harbor_servers))
    per_server_envs = max(16, (args.max_inflight + n_servers - 1) // n_servers + 8)
    server_specs: list[dict[str, Any]] = []
    for i in range(n_servers):
        sp = args.server_port + 10 * i
        cp = args.capture_port + 10 * i
        slog = logs / f"openenv-harbor-{i}.log"
        tdir = pathlib.Path(f"/tmp/harbor-trials-{i}")
        proc, pub_url, active_expose = start_harbor_server(
            dataset_dir=str(tasks_dir),
            server_port=sp,
            capture_port=cp,
            expose=args.expose,
            max_model_len=args.max_model_len,
            max_output_tokens=args.max_output_tokens,
            max_concurrent_envs=per_server_envs,
            trials_dir=tdir,
            log=slog,
        )
        server_specs.append(
            {
                "server_port": sp,
                "capture_port": cp,
                "proc": proc,
                "public_url": pub_url,
                "expose": active_expose,
                "log": slog,
                "trials_dir": tdir,
            }
        )
        if i + 1 < n_servers:
            time.sleep(6)

    if args.tunnel_check_s > 0:
        threading.Thread(
            target=supervise_tunnels,
            kwargs={
                "server_specs": server_specs,
                "dataset_dir": str(tasks_dir),
                "max_model_len": args.max_model_len,
                "max_output_tokens": args.max_output_tokens,
                "max_concurrent_envs": per_server_envs,
                "interval_s": args.tunnel_check_s,
            },
            daemon=True,
        ).start()

    # 5. Serve six independent data parallel replicas of the same model.
    vllm_url = f"http://127.0.0.1:{args.vllm_port}"
    vllm_log = logs / "vllm.log"
    chat_kwargs = {"enable_thinking": True, "preserve_thinking": True} if thinking else {"enable_thinking": False}
    max_num_seqs = max(32, (2 * args.max_inflight + dp_size - 1) // dp_size)

    vllm_cmd = [
        _venv_bin("vllm"),
        "serve",
        str(serve_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.vllm_port),
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        str(dp_size),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--reasoning-parser",
        "qwen3",
        "--tool-call-parser",
        "qwen3_coder",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--default-chat-template-kwargs",
        json.dumps(chat_kwargs),
        "--weight-transfer-config",
        '{"backend":"nccl"}',
    ]
    if args.kv_cache_dtype and args.kv_cache_dtype != "auto":
        vllm_cmd += ["--kv-cache-dtype", args.kv_cache_dtype]
    if args.enable_vllm_lora and dp_size == 1:
        vllm_cmd += [
            "--enable-lora",
            "--max-lora-rank",
            str(args.max_lora_rank),
            "--max-loras",
            str(args.max_loras),
        ]

    vllm_env = build_vllm_env(vllm_gpus, enable_vllm_lora=bool(args.enable_vllm_lora))
    vllm_proc = _spawn(vllm_cmd, vllm_log, env=vllm_env)
    wait_for_vllm(vllm_url, vllm_proc, vllm_log)
    probe_vllm_nanbeige(vllm_url, str(serve_dir), thinking=thinking)

    # 6. Launch the trainer on GPUs 6 and 7.
    (output_dir / "launch_plan.json").write_text(json.dumps({**plan, **manifest, "run_name": run_name}, indent=2))
    servers_csv = ",".join(f"http://127.0.0.1:{s['server_port']}" for s in server_specs)
    train_script = str(scripts_dir / "async_grpo_nanbeige.py")
    launch_prefix = (
        [sys.executable]
        if len(train_gpus) == 1
        else [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(len(train_gpus))]
    )
    sched_file = tasks_dir / "schedule.json"
    train_cmd = [
        *launch_prefix,
        train_script,
        "--server",
        servers_csv,
        "--vllm-url",
        vllm_url,
        "--model",
        str(serve_dir),
        "--split",
        str(tasks_dir),
        "--n-tasks",
        str(n_tasks),
        "--schedule-file",
        str(sched_file),
        "--harness",
        args.harness,
        "--sandbox",
        args.sandbox,
        "--max-inflight",
        str(args.max_inflight),
        "--max-completion-length",
        str(args.max_output_tokens),
        "--token-budget",
        str(args.max_model_len),
        "--run-name",
        run_name,
        "--output-dir",
        str(output_dir),
        *(["--no-thinking"] if not thinking else []),
        *forwarded,
    ]
    trainer_log = logs / "trainer.log"
    print(
        f"[launcher] starting trainer ({len(train_gpus)} GPU(s)) -> {trainer_log}: {' '.join(train_cmd)}", flush=True
    )
    trainer_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": ",".join(train_gpus),
        "PYTHONPATH": env_path,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
        "OPENBLAS_NUM_THREADS": "4",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
    }
    trainer = subprocess.Popen(
        train_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=trainer_env,
        start_new_session=True,
    )
    _children.append(trainer)
    with trainer_log.open("w", encoding="utf-8") as tlog_fh:
        assert trainer.stdout is not None
        for line in trainer.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tlog_fh.write(line)
            tlog_fh.flush()
    rc = trainer.wait()
    print(f"[launcher] training exited with code {rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    try:
        main()
    finally:
        _cleanup()
        sys.stdout.flush()
