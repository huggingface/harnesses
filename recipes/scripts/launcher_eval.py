# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "trl @ git+https://github.com/huggingface/trl.git@main",
#     "openenv[harbor] @ git+https://github.com/huggingface/OpenEnv.git@29c4287a7c555d3683243cb6734fbf546f0720c9",
#     "harbor>=0.24.0",
#     "vllm==0.25.1",
#     "flashinfer-jit-cache==0.6.13",
#     "kernels>=0.17.0,<0.18.0",
#     "flash-linear-attention",
#     "ray",
#     "datasets>=3.2",
#     "peft",
#     "trackio",
#     "transformers>=5.2",
#     "huggingface_hub>=1.22",
# ]
#
# [[tool.uv.index]]
# name = "flashinfer"
# url = "https://flashinfer.ai/whl/cu130"
# explicit = true
#
# [tool.uv.sources]
# flashinfer-jit-cache = { index = "flashinfer" }
# ///
# vllm 0.25.1 pins flashinfer 0.6.13, and the JIT cache must match it. vllm>=0.30 needs mcp>=2, which breaks the
# fastmcp<4 the pinned OpenEnv imports. kernels 0.17.x is what transformers accepts for the flash-attn3 hub kernel,
# flash-linear-attention gives Qwen3.5 its fast linear-attention path, and ray is imported by vLLM's IPC weight transfer.
# causal-conv1d is not listed: PyPI ships no wheel for it, so it would compile from source. The training script loads the
# prebuilt Hub kernel instead.

"""Run `async_grpo_harbor.py` on Hugging Face Jobs: one job, one command.

A Job gives you one container and one command, and this recipe needs three processes. The launcher
wraps them:

    openenv harbor serve   (CPU)     the Harbor dataset + the capture proxy, published over a tunnel
    vllm serve             (GPU 0)   the policy the agent calls and the trainer syncs weights into
    async_grpo_harbor.py   (GPU 1)   the training script, downloaded and run unmodified

The trainer and vLLM share a host for NCCL weight sync. The capture proxy is tunneled to the remote
sandbox. The training script is downloaded from `--train-script-url`; OpenEnv uses the revision below.

Requirements:
  - A Hugging Face account with a positive credit balance; Jobs is pay-as-you-go.
  - `HF_TOKEN` and a sandbox credential (`E2B_API_KEY` for the default backend) as job secrets.

Run:

```sh
hf jobs uv run \
    --flavor h200x2 \
    --image huggingface/trl \
    --secrets HF_TOKEN --secrets E2B_API_KEY \
    --timeout 7200s \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_grpo_harbor/launcher.py
```

Add a bucket so checkpoints, logs and the trackio database outlive the container, which is otherwise ephemeral:

```sh
hf jobs uv run --flavor h200x2 --image huggingface/trl \
    --secrets HF_TOKEN --secrets E2B_API_KEY --timeout 7200s \
    --volume hf://buckets/<user>/<bucket>:/outputs \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_grpo_harbor/launcher.py \
    -- --data-root /outputs --max-steps 20
```

(`/data` is reserved for Jobs artifacts when the script is a local file, hence `/outputs` and `--data-root`.)

Anything after `--` is forwarded to the training script, so its full argument surface is available:
`--model`, `--split`, `--harness`, `--sandbox`, `--max-steps`, and so on.

One GPU, LoRA, HF sandboxes: vLLM and the trainer share the GPU (`--weight-transfer ipc`), each rollout runs in an HF
sandbox job, and `--n-tasks`/`--difficulty` select the tasks (downloaded and patched at start-up). `HF_TOKEN` is the
only secret: the tasks download their data with it and HF sandboxes authenticate with it. Hopper only (flash-attn3).

```sh
hf jobs uv run --flavor h200 --image huggingface/trl --secrets HF_TOKEN --timeout 12h \
    --volume hf://buckets/<user>/<bucket>:/outputs \
    https://raw.githubusercontent.com/huggingface/trl/main/examples/async_grpo_harbor/launcher.py -- \
    --data-root /outputs \
    --train-script-url https://raw.githubusercontent.com/huggingface/trl/main/examples/async_grpo_harbor/async_grpo_harbor.py \
    --model Qwen/Qwen3.5-0.8B --harness pi --split FineEnvs/SmolDataEnvs-harbor-train --n-tasks 1000 --difficulty easy \
    --sandbox hf-sandbox --docker-image docker.io/savatar101/env-data-agent-train:base \
    --vllm-device 0 --train-device 0 --weight-transfer ipc --gpu-memory-utilization 0.3 --token-budget 65536 \
    --max-inflight 32 --max-steps 200 --save-steps 25 --save-total-limit 0 --lora-r 32 --learning-rate 2e-5 \
    --attn-implementation kernels-community/flash-attn3 \
    --num-generations 8 --temperature 0.8 --max-completion-length 16384 --agent-step-limit 17 --agent-timeout 600 \
    --per-device-train-batch-size 4 --gradient-accumulation-steps 4
```
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pathlib
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


# Use --train-script-url to test an unmerged revision.
TRAIN_SCRIPT_URL = (
    "https://raw.githubusercontent.com/huggingface/trl/main/examples/async_grpo_harbor/async_grpo_harbor.py"
)
DATA_ROOT = pathlib.Path(os.environ.get("DATA_ROOT", "/data"))
OPENENV_REVISION = "29c4287a7c555d3683243cb6734fbf546f0720c9"

_children: list[subprocess.Popen] = []
_stopping = threading.Event()


def _spawn(cmd: list[str], log_path: pathlib.Path | None, env: dict[str, str] | None = None) -> subprocess.Popen:
    """Start a child in a process group so cleanup also stops its workers."""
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
    print(f"[launcher] pid={proc.pid} {' '.join(cmd[:3])} ... -> {log_path}", flush=True)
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


def _http_json_has(url: str, key: str, timeout: float = 15.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            import json

            return key in json.loads(resp.read().decode())
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_for_public_proxy(
    log: pathlib.Path, capture_port: int, deadline_s: float = 420.0, proc: subprocess.Popen | None = None
) -> str:
    """Return the public URL after its health endpoint reaches the capture proxy; give up early if `proc` exits."""
    started = time.monotonic()
    url: str | None = None
    while time.monotonic() - started < deadline_s and (proc is None or proc.poll() is None):
        latest = _published_url(log, capture_port)
        if latest and latest != url:
            url = latest
            print(f"[launcher] server published {url}; verifying it reaches the proxy", flush=True)
        if url and _http_json_has(f"{url}/health", "status"):
            print(f"[launcher] capture proxy reachable at {url}", flush=True)
            return url
        time.sleep(5)
    tail = log.read_text(encoding="utf-8", errors="replace")[-1500:] if log.exists() else "(no log)"
    if proc is not None and proc.poll() is not None:
        raise RuntimeError(f"the Harbor server exited ({proc.returncode}) before the proxy was reachable\n{tail}")
    raise RuntimeError(f"the capture proxy never became publicly reachable in {deadline_s:.0f}s\n{tail}")


def _serve_cmd(args: argparse.Namespace) -> list[str]:
    return [
        "openenv", "harbor", "serve",
        "--dataset", args.split,
        "--port", str(args.server_port),
        "--capture-port", str(args.capture_port),
        "--expose", args.expose,
        "--max-output-tokens", str(args.max_output_tokens),
    ]  # fmt: skip


def start_harbor_server(args: argparse.Namespace, log: pathlib.Path) -> str:
    """Start the server and return its verified public proxy URL.

    Cloudflare refuses some quick tunnels (554688 and 555134 got no URL, on two nodes): a failed cloudflare tunnel is
    asked for once more, then the server moves to gradio's share relay for the rest of the job (`args.expose` changes,
    so the supervisor's restarts use gradio too). Each failed try's server log is kept next to the log.
    """
    tries = [args.expose, args.expose, "gradio"] if args.expose == "cloudflare" else [args.expose]
    for attempt, expose in enumerate(tries):
        if expose != args.expose:
            print(f"[launcher] WARNING falling back to --expose {expose} for the rest of the job", flush=True)
            args.expose = expose
        # The factory keeps one metadata connection in addition to its rollout sessions.
        proc = _spawn(_serve_cmd(args), log, env={"MAX_CONCURRENT_ENVS": str(args.max_inflight + 1)})
        try:
            return wait_for_public_proxy(log, args.capture_port, proc=proc)
        except RuntimeError as exc:
            if attempt == len(tries) - 1:
                raise
            reason = str(exc).splitlines()[0]
            print(f"[launcher] tunnel try {attempt + 1}/{len(tries)} failed (--expose {expose}): {reason}", flush=True)
            _stop_process(proc)
            _children.remove(proc)
            if log.exists():
                shutil.copy(log, log.with_name(f"{log.stem}.failed-{attempt + 1}{log.suffix}"))
            time.sleep(15)  # Cloudflare refuses quick tunnels asked for in quick succession
    raise AssertionError("unreachable")


def supervise_tunnel(args: argparse.Namespace, log: pathlib.Path, interval_s: float) -> None:
    """Restart after two failed public health checks. Existing sessions may be lost."""
    if interval_s <= 0:
        return
    consecutive = 0
    while not _stopping.wait(interval_s):
        url = _published_url(log, args.capture_port)
        if url and _http_json_has(f"{url}/health", "status"):
            consecutive = 0
            continue
        consecutive += 1
        print(f"[launcher] tunnel probe failed ({consecutive}/2) for {url or '<no url yet>'}", flush=True)
        if consecutive < 2:
            continue
        print("[launcher] the published proxy is not reachable; restarting the Harbor server", flush=True)
        for proc in list(_children):
            if proc.args[:3] == ["openenv", "harbor", "serve"] and str(args.server_port) in proc.args:
                _stop_process(proc)
                _children.remove(proc)
        if _stopping.is_set():
            return
        try:
            new_url = start_harbor_server(args, log)
            print(f"[launcher] Harbor server back up; proxy now {new_url}", flush=True)
            consecutive = 0
        except RuntimeError as exc:
            print(f"[launcher] WARNING could not republish the proxy: {exc}", flush=True)


def _published_url(log: pathlib.Path, capture_port: int) -> str | None:
    """The most recent published URL in the server log, or None."""
    if not log.exists():
        return None
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(encoding="utf-8", errors="replace"))
    found = re.findall(rf"capture\s+:{capture_port}\s+->\s+(https://\S+)", text)
    return found[-1].rstrip(".,") if found else None


def install_vllm(args: argparse.Namespace) -> str:
    """The `vllm` to run: on PATH, or with --vllm-commit that commit's nightly in its own venv, --vllm-overlay files on top."""
    if not args.vllm_commit:
        return "vllm"
    venv = pathlib.Path("vllm-venv").resolve()
    python = str(venv / "bin" / "python")
    # A sweep evaluates the same model on several splits in one job, so the venv may already be there
    if not pathlib.Path(python).exists():
        subprocess.run(["uv", "venv", "-q", "--python", "3.12", str(venv)], check=True)
        # The commit's own wheel by URL: its version is a pre-release (`0.34.0rc1.devN+g<sha>`), which the resolver
        # would otherwise skip for the PyPI release of the same base version (0.34.0 cannot load Qwen3.8-Flash-Next
        # with tensor parallelism)
        index = f"https://wheels.vllm.ai/{args.vllm_commit}/vllm/"
        page = urllib.request.urlopen(index).read().decode()
        wheel = next(href for href in re.findall(r'href="([^"]+\.whl)"', page) if platform.machine() in href)
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", python, "--torch-backend", "auto", urllib.parse.urljoin(index, wheel)],
            check=True,
        )  # fmt: skip
    site = subprocess.check_output([python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], text=True)
    for url in args.vllm_overlay:
        urllib.request.urlretrieve(url, pathlib.Path(site.strip(), re.split(r"/[0-9a-f]{40}/", url, maxsplit=1)[1]))
    print(f"[launcher] vLLM {args.vllm_commit[:10]} in {venv}, {len(args.vllm_overlay)} overlaid file(s)", flush=True)
    return str(venv / "bin" / "vllm")


def wait_for_vllm(url: str, proc: subprocess.Popen, log: pathlib.Path, deadline_s: float | None = None) -> None:
    """Block until vLLM answers /health, failing fast with its log if it died instead.

    The deadline defaults to VLLM_READY_TIMEOUT_S (1200 s): a first start on a node compiles flashinfer's kernels into
    ~/.cache/flashinfer, which can take longer, and a wait killed mid-build makes the next start build again.
    """
    deadline_s = deadline_s or float(os.environ.get("VLLM_READY_TIMEOUT_S", "1200"))
    started = time.monotonic()
    while time.monotonic() - started < deadline_s:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vLLM exited {proc.returncode} before serving\n{log.read_text(encoding='utf-8', errors='replace')[-2000:]}"
            )
        if _http_ok(f"{url}/health"):
            print(f"[launcher] vLLM ready at {url}", flush=True)
            return
        time.sleep(5)
    raise RuntimeError(f"vLLM did not become ready in {deadline_s:.0f}s")


def warm_sandbox_template(args: argparse.Namespace, vllm_url: str, logs: pathlib.Path) -> None:
    """Warm task 0's sandbox image before concurrent rollouts can race its first build."""
    cmd = [
        "openenv", "harbor", "rollout",
        "--llm-url", vllm_url,
        "--model", args.model,
        "--dataset", args.split,
        "--harness", args.harness,
        "--sandbox", args.sandbox,
        "--task-index", "0",
        "-n", "1",
        # Its own capture proxy; the default 8100 collides when several launchers share a host.
        "--port", str(args.capture_port + 1),
    ]  # fmt: skip
    log = logs / "warm-template.log"
    print("[launcher] warming the sandbox template (one serial rollout) ...", flush=True)
    started = time.monotonic()
    rc = _spawn(cmd, log).wait()
    took = time.monotonic() - started
    if rc != 0:
        # A verifier failure does not imply that the image build failed.
        print(f"[launcher] WARNING warm rollout exited {rc} after {took:.0f}s; continuing", flush=True)
        print(f"[launcher] WARNING tail:\n{log.read_text(encoding='utf-8', errors='replace')[-800:]}", flush=True)
    else:
        print(f"[launcher] template warm after {took:.0f}s", flush=True)


def merge_lora(adapter: str, out: pathlib.Path) -> str:
    """Merge a LoRA checkpoint into its base model (the class TRL trained) so vLLM can serve it."""
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer

    from trl.trainer.utils import create_model_from_path

    # On CPU: this process outlives the merge, and GPU memory it touched would stay reserved and starve vLLM.
    base = create_model_from_path(
        PeftConfig.from_pretrained(adapter).base_model_name_or_path, dtype=torch.bfloat16, device_map="cpu"
    )
    PeftModel.from_pretrained(base, adapter).merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
    return str(out)


def run_eval(args: argparse.Namespace, data_root: pathlib.Path, env_path: str) -> int:
    """Evaluate each of `--eval-checkpoints` in turn on the prepared test tasks; results go to <data root>/eval/.

    A LoRA checkpoint is merged into its base and served alone, as the base model is: no other policy shares its vLLM
    or its prefix cache. An entry is `<path, glob or Hub id>[@<harnesses>]`, defaulting to `--eval-harnesses`.
    """
    script = pathlib.Path("evaluate_harbor.py")
    urllib.request.urlretrieve(args.eval_script_url, script)
    # A run folder stands for all of its checkpoints, in step order.
    entries = []
    for entry in args.eval_checkpoints:
        pattern, _, harnesses = entry.partition("@")
        harnesses = harnesses or args.eval_harnesses
        for path in sorted(glob.glob(pattern)) or [pattern]:
            found = sorted(pathlib.Path(path).glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
            entries += [(str(p), harnesses) for p in found] if found else [(path, harnesses)]
    rc = 0
    for checkpoint, harnesses in entries:
        # /outputs/runs/<run>/checkpoint-N -> runs_<run>_checkpoint-N; a Hub id keeps its name.
        label = re.sub(
            r"[^\w.-]+",
            "_",
            str(pathlib.Path(checkpoint).resolve().relative_to(data_root.resolve()))
            if checkpoint.startswith(str(data_root))
            else checkpoint,
        )
        label += f"_{args.eval_tag}" if args.eval_tag else ""  # keeps evals of the same policy on other tasks apart
        out = data_root / "eval" / label
        out.mkdir(parents=True, exist_ok=True)
        summary = out / "summary.json"
        if summary.exists() and not (args.reevaluate or args.rerun_timeouts):
            done = json.loads(summary.read_text())
            same_harnesses = sorted(done["harnesses"]) == sorted(harnesses.split(","))
            if same_harnesses and done["overall"]["coverage"] >= 1:
                print(f"[launcher] {checkpoint} already evaluated, skipping ({summary})", flush=True)
                continue
        if (args.reevaluate or args.rerun_timeouts) and (out / "pairs").is_dir():
            # evaluate_harbor.py reruns only ungraded pairs, and a timed-out pair is graded 0: set them all aside, or with
            # --rerun-timeouts only the failures that ran into the agent timeout, file by file (the bucket mount renames
            # files, not necessarily directories)
            aside = out / f"pairs-replaced-{int(time.time())}"
            aside.mkdir()
            for pair in (out / "pairs").glob("*.json"):
                record = json.loads(pair.read_text())
                timed_out = not record.get("reward") and (record.get("elapsed_s") or 0) >= 0.97 * args.agent_timeout
                if args.rerun_timeouts and not timed_out:
                    continue
                pair.rename(aside / pair.name)
        trials = pathlib.Path("trials") / label  # local disk: thousands of small files are slow on the bucket
        print(f"[launcher] evaluating {checkpoint} -> {out}", flush=True)

        served = checkpoint
        if (pathlib.Path(checkpoint) / "adapter_config.json").exists():
            served = merge_lora(checkpoint, pathlib.Path("merged") / label)
        # One server per policy, so its trial folders stay apart; the factories keep one connection per harness.
        # Logs named per job: jobs evaluating one policy under different harnesses share `out`, and a job opening the
        # other's log empties it, so the other never found its public URL there
        job = os.environ.get("JOB_ID") or str(os.getpid())
        server_log, vllm_log = out / f"openenv-server-{job}.log", out / f"vllm-{job}.log"
        server = _spawn(
            _serve_cmd(args),
            server_log,
            env={
                "MAX_CONCURRENT_ENVS": str(args.max_inflight + 8),
                "OPENENV_HARBOR_TRIALS_DIR": str(trials.resolve()),
            },
        )
        vllm_url = f"http://127.0.0.1:{args.vllm_port}"
        vllm_cmd = [
            install_vllm(args), "serve", served,
            "--served-model-name", args.model,  # the name the harnesses ask for
            "--language-model-only",  # checkpoints carry no image processor, and the agents send text only
            "--host", "0.0.0.0", "--port", str(args.vllm_port), "--trust-remote-code",
            "--max-model-len", str(args.max_model_len),
            "--enable-auto-tool-choice", "--tool-call-parser", args.tool_call_parser,
            "--reasoning-parser", args.reasoning_parser,
            "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        ]  # fmt: skip
        if not args.thinking:
            vllm_cmd += ["--default-chat-template-kwargs", '{"enable_thinking": false}']
        if args.gpu_memory_utilization is not None:
            vllm_cmd += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
        vllm_cmd += shlex.split(args.vllm_extra_args)  # e.g. prefix caching, as the base was evaluated
        vllm = _spawn(vllm_cmd, vllm_log, env={"CUDA_VISIBLE_DEVICES": args.vllm_device})
        try:
            wait_for_public_proxy(server_log, args.capture_port)
            wait_for_vllm(vllm_url, vllm, vllm_log)
            cmd = [
                sys.executable, str(script),
                "--server", f"http://127.0.0.1:{args.server_port}", "--vllm-url", vllm_url,
                "--model", args.model, "--checkpoint", checkpoint, "--split", args.split,
                "--harnesses", harnesses, "--sandbox", args.sandbox,
                "--n-tasks", str(args.n_tasks), "--concurrency", str(args.max_inflight), "--output-dir", str(out),
                "--agent-step-limit", str(args.agent_step_limit), "--agent-timeout", str(args.agent_timeout),
                "--temperature", str(args.eval_temperature),
            ]  # fmt: skip
            with open(out / "eval.log", "w") as log:
                env = {**os.environ, "PYTHONPATH": env_path}
                rc |= subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            print((out / "eval.log").read_text().rsplit("\n\n", 1)[-1], flush=True)  # the summary table
        finally:
            for proc in (vllm, server):
                _stop_process(proc)
                _children.remove(proc)
            if served != checkpoint:  # the merged copy, ~54 GB for the 27B: the next checkpoint needs the disk
                shutil.rmtree(served, ignore_errors=True)
            if trials.exists():  # one archive per policy, for analyze_trajectories.py / compare_trajectories.py
                # A rerun's trials hold only the pairs it redid: keep the previous archive under its date, never overwrite it
                if (out / "trials.tar.gz").exists():
                    old = out / "trials.tar.gz"
                    old.rename(out / f"trials-{int(old.stat().st_mtime)}.tar.gz")
                with tarfile.open(out / "trials.tar.gz", "w:gz") as tar:
                    tar.add(trials, arcname="trials")
    return rc


def run_eval_lora(args: argparse.Namespace, data_root: pathlib.Path, env_path: str) -> int:
    """Evaluate every `--eval-checkpoints` entry at once: one vLLM serves the base and each LoRA adapter by name.

    Agent rollouts wait on sandboxes far more than on the GPU, so the policies share one server and run concurrently,
    each with its own harbor server. An entry is `<path or Hub id>[@<harnesses>]`, defaulting to `--eval-harnesses`.
    """
    script = pathlib.Path("evaluate_harbor.py")
    urllib.request.urlretrieve(args.eval_script_url, script)
    evals = []  # (checkpoint, harnesses, label, out, bench)
    # A run folder stands for its checkpoints, in step order: those whose adapter weights have arrived (the bucket sync
    # sends adapter_config.json first), so a scheduled listener only picks up complete ones. A run folder may be a glob
    # (`/outputs/runs/*-373300-*`): its name ends in a hash unknown when the listener is scheduled.
    entries = []
    for entry in args.eval_checkpoints:
        pattern, at, harnesses = entry.partition("@")
        for path in sorted(glob.glob(pattern)) or [pattern]:
            found = sorted(pathlib.Path(path).glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
            done = [f"{p}{at}{harnesses}" for p in found if (p / "adapter_model.safetensors").exists()]
            entries += done if found else [f"{path}{at}{harnesses}"]
    # Each policy under each benchmark (--also-eval): the adapter is served once per benchmark label
    for bench, entry in ((b, e) for b in args.benches for e in entries):
        if args.max_eval_checkpoints and sum(e[4] is bench for e in evals) == args.max_eval_checkpoints:
            continue
        checkpoint, _, harnesses = entry.partition("@")
        harnesses = harnesses or args.eval_harnesses
        label = re.sub(
            r"[^\w.-]+",
            "_",
            str(pathlib.Path(checkpoint).resolve().relative_to(data_root.resolve()))
            if checkpoint.startswith(str(data_root))
            else checkpoint,
        )
        label += f"_{bench.eval_tag}" if bench.eval_tag else ""
        out = data_root / "eval" / label
        summary = out / "summary.json"
        if summary.exists() and not (args.reevaluate or args.rerun_timeouts):
            done = json.loads(summary.read_text())
            if sorted(done["harnesses"]) == sorted(harnesses.split(",")) and done["overall"]["coverage"] >= 1:
                print(f"[launcher] {checkpoint} already evaluated, skipping ({summary})", flush=True)
                continue
        out.mkdir(parents=True, exist_ok=True)
        if (args.reevaluate or args.rerun_timeouts) and (out / "pairs").is_dir():
            # evaluate_harbor.py reruns only ungraded pairs, and a timed-out pair is graded 0: set them all aside, or with
            # --rerun-timeouts only the failures that ran into the agent timeout, file by file (the bucket mount renames
            # files, not necessarily directories)
            aside = out / f"pairs-replaced-{int(time.time())}"
            aside.mkdir()
            for pair in (out / "pairs").glob("*.json"):
                record = json.loads(pair.read_text())
                timed_out = not record.get("reward") and (record.get("elapsed_s") or 0) >= 0.97 * bench.agent_timeout
                if args.rerun_timeouts and not timed_out:
                    continue
                pair.rename(aside / pair.name)
        # A rollout that never reached the model (no_turns) is graded 0 but is an infrastructure failure, not the model's
        # result: set it aside so it runs again
        no_turns = [p for p in (out / "pairs").glob("*.json") if "no_turns" in str(json.loads(p.read_text()).get("error"))]
        if no_turns:
            aside = out / f"pairs-infra-{int(time.time())}"
            aside.mkdir()
            for pair in no_turns:
                pair.rename(aside / pair.name)
        evals.append((checkpoint, harnesses, label, out, bench))
    if not evals:
        return 0

    # The base is served under `--model`; each adapter once, under its label without the benchmark tag, the name its
    # requests ask for under every benchmark. One slot per benchmark label instead reserved 20 LoRA slots for 3
    # Qwen3.8-Flash-Next checkpoints, about 3.9 GiB each per GPU, and vLLM ran out of memory at startup.
    adapters = {
        label.removesuffix(f"_{bench.eval_tag}"): c
        for c, _, label, _, bench in evals
        if (pathlib.Path(c) / "adapter_config.json").exists()
    }
    vllm_url = f"http://127.0.0.1:{args.vllm_port}"
    vllm_cmd = [
        install_vllm(args), "serve", args.model,
        "--language-model-only",
        "--host", "0.0.0.0", "--port", str(args.vllm_port), "--trust-remote-code",
        "--max-model-len", str(args.max_model_len),
        "--enable-auto-tool-choice", "--tool-call-parser", args.tool_call_parser,
        "--reasoning-parser", args.reasoning_parser,
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
    ]  # fmt: skip
    if not args.thinking:
        vllm_cmd += ["--default-chat-template-kwargs", '{"enable_thinking": false}']
    if adapters:
        rank = max(json.loads((pathlib.Path(c) / "adapter_config.json").read_text())["r"] for c in adapters.values())
        vllm_cmd += ["--enable-lora", "--max-lora-rank", str(rank), "--max-loras", str(len(adapters))]
        vllm_cmd += ["--lora-modules", *(f"{name}={c}" for name, c in adapters.items())]
    if args.gpu_memory_utilization is not None:
        vllm_cmd += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
    vllm_cmd += shlex.split(args.vllm_extra_args)
    logs = data_root / "eval" / "logs" / (os.environ.get("JOB_ID") or os.environ.get("HF_JOB_ID") or "local")
    logs.mkdir(parents=True, exist_ok=True)
    vllm = _spawn(vllm_cmd, logs / "vllm.log", env={"CUDA_VISIBLE_DEVICES": args.vllm_device})

    # One harbor server per policy, on its own ports, so trial folders and tunnels stay apart.
    # Capture ports start past the last server port: with more than 10 policies the two ranges would overlap.
    capture_base = max(args.capture_port, args.server_port + 10 * len(evals))
    runs = []
    for i, (checkpoint, harnesses, label, out, bench) in enumerate(evals):
        server_args = argparse.Namespace(
            **{**vars(bench), "server_port": args.server_port + 10 * i, "capture_port": capture_base + 10 * i}
        )
        trials = pathlib.Path("trials") / label  # local disk: thousands of small files are slow on the bucket
        server = _spawn(
            _serve_cmd(server_args),
            out / "openenv-server.log",
            env={"MAX_CONCURRENT_ENVS": str(args.max_inflight + 8), "OPENENV_HARBOR_TRIALS_DIR": str(trials.resolve())},
        )
        runs.append((checkpoint, harnesses, label, out, server_args, trials, server))
        # Cloudflare refuses quick tunnels asked for all at once: space the servers out
        time.sleep(15)
    rc = 0
    # Cloudflare refuses some quick tunnels even when spaced out: restart the server twice, the second time on
    # gradio's share server. A policy whose tunnel still never comes up is left for a later run.
    reachable = []
    for run in runs:
        checkpoint, harnesses, label, out, server_args, trials, server = run
        for attempt, expose in enumerate((server_args.expose, server_args.expose, "gradio")):
            if attempt:
                server_args.expose = expose
                print(f"[launcher] restarting the server for {label} with --expose {expose}", flush=True)
                server = _spawn(
                    _serve_cmd(server_args),
                    out / "openenv-server.log",
                    env={"MAX_CONCURRENT_ENVS": str(args.max_inflight + 8), "OPENENV_HARBOR_TRIALS_DIR": str(trials.resolve())},
                )
            try:
                wait_for_public_proxy(out / "openenv-server.log", server_args.capture_port, proc=server)
                reachable.append((checkpoint, harnesses, label, out, server_args, trials, server))
                break
            except RuntimeError as e:
                print(f"[launcher] tunnel failed for {checkpoint} (--expose {expose}): {e}", flush=True)
                _stop_process(server)
        else:
            print(f"[launcher] skipping {checkpoint}: no tunnel after 3 tries", flush=True)
            rc = 1
    runs = reachable
    wait_for_vllm(vllm_url, vllm, logs / "vllm.log")

    procs = []
    for checkpoint, harnesses, label, out, server_args, trials, server in runs:
        adapter = (pathlib.Path(checkpoint) / "adapter_config.json").exists()
        served = label.removesuffix(f"_{server_args.eval_tag}") if adapter else args.model
        cmd = [
            sys.executable, str(script),
            "--server", f"http://127.0.0.1:{server_args.server_port}", "--vllm-url", vllm_url,
            "--model", served, "--checkpoint", checkpoint, "--split", server_args.split,
            "--harnesses", harnesses, "--sandbox", args.sandbox,
            "--n-tasks", str(server_args.n_tasks), "--concurrency", str(args.max_inflight), "--output-dir", str(out),
                "--agent-step-limit", str(server_args.agent_step_limit), "--agent-timeout", str(server_args.agent_timeout),
            "--temperature", str(args.eval_temperature),
        ]  # fmt: skip
        print(f"[launcher] evaluating {checkpoint} under {harnesses} -> {out}", flush=True)
        log = open(out / "eval.log", "w")
        env = {**os.environ, "PYTHONPATH": env_path}
        procs.append((out, trials, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)))
    for out, trials, proc in procs:
        rc |= proc.wait()
        print(f"[launcher] {out.name}:\n" + (out / "eval.log").read_text().rsplit("\n\n", 1)[-1], flush=True)
        if trials.exists():  # one archive per policy, for analyze_trajectories.py / compare_trajectories.py
            # A rerun's trials hold only the pairs it redid: keep the previous archive under its date, never overwrite it
            if (out / "trials.tar.gz").exists():
                old = out / "trials.tar.gz"
                old.rename(out / f"trials-{int(old.stat().st_mtime)}.tar.gz")
            with tarfile.open(out / "trials.tar.gz", "w:gz") as tar:
                tar.add(trials, arcname="trials")
    return rc


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--split", default="AdithyaSK/data_agent_rl_environment_train")
    p.add_argument("--harness", default="mini-swe-agent")
    p.add_argument("--sandbox", default="e2b")
    p.add_argument("--max-inflight", type=int, default=8)
    p.add_argument("--server-port", type=int, default=8200)
    p.add_argument("--capture-port", type=int, default=8300)
    # The capture proxy clamps every model response to this. A thinking model planning a whole project can spend more
    # on its first turn: cut off mid-thought, it never calls a tool and pi and opencode end the session.
    p.add_argument("--max-output-tokens", type=int, default=8192)
    p.add_argument("--vllm-port", type=int, default=8000)
    p.add_argument("--vllm-device", default="0")
    p.add_argument("--train-device", default="1")  # the trainer; NCCL weight sync needs the same host
    # `ipc` shares one GPU between vLLM and the trainer (same --vllm-device and --train-device); `nccl` needs two.
    p.add_argument("--weight-transfer", choices=("nccl", "ipc"), default="nccl")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="vLLM's share; lower it when colocated")
    p.add_argument("--max-model-len", type=int, default=131072)
    # DeepSeek Harness (`--harness deepseek-harness` or `@deepseek-harness`): its agent class, and the reasoning effort it
    # sends on every model call (the harness-leaderboard runs Inkling 2 Mini at max)
    p.add_argument("--deepseek-harness-module", default="", help=argparse.SUPPRESS)  # unused: OpenEnv has the class
    p.add_argument("--deepseek-harness-effort", default="", help="none, low, medium, high, xhigh or max")
    # Oh My Pi (`oh-my-pi`, OpenEnv's own seam): the built-in tools it may use
    p.add_argument("--oh-my-pi-tools", default="read,bash,edit,write,grep,glob", help="comma-separated omp tools")
    p.add_argument("--tool-call-parser", default="qwen3_xml")  # Qwen3.5; use `hermes` for most others
    p.add_argument("--reasoning-parser", default="qwen3")
    p.add_argument("--train-script-url", default=TRAIN_SCRIPT_URL)
    p.add_argument("--data-root", default=str(DATA_ROOT))
    # Off by default, so LFM hermes runs keep thinking. On for Qwen3.8 under hermes (see the patch below).
    p.add_argument("--no-responses-thinking", action="store_true", help="Responses requests run without thinking")
    p.add_argument("--skip-warm", action="store_true")
    p.add_argument("--tunnel-check-s", type=float, default=60.0)  # 0 disables the supervisor
    # How sandboxes reach the capture proxy: `cloudflare` (a quick tunnel, no account) or `gradio` (its share relay).
    p.add_argument("--expose", choices=("cloudflare", "gradio"), default="cloudflare")
    # With --n-tasks, a Hub --split is downloaded once into the data root (only the selected tasks), patched below, and
    # served from local disk. --n-tasks is also forwarded to the training script.
    p.add_argument("--n-tasks", type=int, default=None)
    p.add_argument("--task-offset", type=int, default=0, help="skip the first N tasks, e.g. the ones trained on")
    p.add_argument("--difficulty", default="", help="e.g. `easy`, `easy,medium` or `easy:33,medium:17`")
    # Tasks the sandboxes cannot run, e.g. Terminal-Bench 4.1's three GPU tasks (HF sandboxes have no GPU)
    p.add_argument("--exclude-tasks", default="", help="comma-separated task folder names to leave out")
    p.add_argument("--docker-image", default="", help="prebuilt image replacing the tasks' own (hf-sandbox needs one when they pin none)")
    p.add_argument("--sandbox-memory-mb", type=int, default=4096)  # tasks ship 1024, too little for agents + pandas
    # Evaluation mode: no training. Each policy (Hub id or checkpoint folder) is served in turn and evaluated with
    # evaluate_harbor.py on the --n-tasks prepared tasks of --split, under every --eval-harnesses.
    p.add_argument("--eval-checkpoints", nargs="+", default=None)
    # With --eval-lora, at most this many checkpoints not yet evaluated, oldest first: a scheduled listener's batch size
    p.add_argument("--max-eval-checkpoints", type=int, default=None)
    # Evaluate again checkpoints already evaluated, e.g. after an eval whose rollouts all timed out on an overloaded server
    p.add_argument("--reevaluate", action="store_true")
    # Rerun only the pairs that failed at the agent timeout, e.g. after an eval on a server too loaded for its sessions
    p.add_argument("--rerun-timeouts", action="store_true")
    # Sampling temperature of evaluate_harbor.py; training samples at async_grpo_harbor.py's --temperature
    p.add_argument("--eval-temperature", type=float, default=0.8)
    p.add_argument("--eval-tag", default="", help="suffix for the eval/ folders, e.g. `train-heldout`")
    # As the model was trained with: a model that needs more steps (TwIL-8B on hard tasks) is scored with its own budget
    p.add_argument("--agent-step-limit", type=int, default=17)
    p.add_argument("--agent-timeout", type=float, default=600.0)
    p.add_argument("--eval-harnesses", default="opencode,mini-swe-agent,pi,openhands-sdk")
    p.add_argument("--eval-lora", action="store_true", help="serve all adapters on one vLLM and evaluate concurrently")
    # With --eval-lora: another benchmark for the same policies, on the same vLLM, as JSON overriding the main one's
    # split, n_tasks, eval_tag, agent_step_limit, agent_timeout and sandbox_memory_mb. Repeatable.
    p.add_argument("--also-eval", action="append", default=[], help='e.g. \'{"split": "...", "n_tasks": 51, "eval_tag": "sbp"}\'')
    # Evaluate as the policy trained: LFM3 trained with its chat template's thinking on, LFM2.5's evals ran without.
    p.add_argument("--thinking", action="store_true", help="keep the chat template's thinking default (--eval-lora)")
    # See launcher_train.py: a vLLM nightly in its own venv, with an unmerged PR's Python and Triton files on top.
    # Appended to `vllm serve` (--eval-lora), as in launcher_train.py, e.g. "--chat-template /outputs/<model>.jinja"
    p.add_argument("--vllm-extra-args", default="")
    p.add_argument("--vllm-commit", default="")
    p.add_argument("--vllm-overlay", action="append", default=[])
    # Read from the mounted bucket. Not passed on the command line: `hf jobs uv run` treats path-like args as local files.
    p.add_argument("--eval-script-url", default="file:///outputs/evaluate_harbor.py")
    return p.parse_known_args()


def stage_tasks(args: argparse.Namespace, data_root: pathlib.Path, target: pathlib.Path) -> str:
    """The `--split` the server reads: with --n-tasks, a Hub split's selected tasks prepared in `target` (the local folder)."""
    if args.n_tasks and not os.path.isdir(args.split):
        # Served from local disk: thousands of small files are slow to write to a bucket and slow for the server to read
        # there. The bucket keeps one archive per task selection, so a relaunch unpacks it instead of preparing again.
        # A sweep runs several launchers in one job: tasks a previous one unpacked here would join this split's
        shutil.rmtree(target, ignore_errors=True)
        selection = [args.split, args.n_tasks, args.task_offset, args.difficulty, args.docker_image, args.sandbox_memory_mb, "image-replaced", "no-hf-token", "internet"]
        if args.exclude_tasks:  # only then: the archives of earlier selections keep their names
            selection.append(args.exclude_tasks)
        archive = data_root / f"tasks-{hashlib.sha1(json.dumps(selection).encode()).hexdigest()[:12]}.tar.gz"
        if archive.exists():
            with tarfile.open(archive) as tar:
                tar.extractall(target, filter="data")
            print(f"[launcher] unpacked the tasks prepared earlier from {archive}", flush=True)
        else:
            prepare_tasks(args, target)
            partial = archive.with_name(f"{archive.name}.{os.uname().nodename}-{os.getpid()}.partial")  # one per process: jobs preparing the same tasks at once
            with tarfile.open(partial, "w:gz") as tar:
                tar.add(target, arcname=".")
            partial.rename(archive)  # a crash mid-write never leaves a truncated archive under the final name
            print(f"[launcher] saved the prepared tasks to {archive}", flush=True)
        return str(target)
    return args.split


def prepare_tasks(args: argparse.Namespace, target: pathlib.Path) -> str:
    """Download the first `--n-tasks` tasks of `--split` after `--task-offset` (filtered by `--difficulty`, without
    `--exclude-tasks`) and patch their task.toml."""
    from huggingface_hub import HfApi, snapshot_download

    # `REPO@REVISION` pins the dataset, so a split taken by position (the first N, or everything after an offset) stays
    # the same set of tasks while the dataset grows
    repo, _, revision = args.split.partition("@")
    revision = revision or None
    names = sorted(
        e.path for e in HfApi().list_repo_tree(repo, path_in_repo="tasks", repo_type="dataset", revision=revision)
    )
    names = names[args.task_offset :]
    excluded = {f"tasks/{name}" for name in args.exclude_tasks.split(",") if name}
    names = [p for p in names if p not in excluded]
    # {difficulty: how many to keep, None for all}
    quotas = {d: int(n) if n else None for d, _, n in (s.partition(":") for s in args.difficulty.split(",") if s)}
    if quotas:
        # Read every task.toml from a cache outside `target`: a folder holding only task.toml would count as a task.
        tomls = snapshot_download(
            repo,
            repo_type="dataset",
            revision=revision,
            allow_patterns=[f"{p}/task.toml" for p in names],
            cache_dir=f"{target}-toml-cache",
        )
        found = {
            p: re.search(r'^difficulty = "(\w+)"', pathlib.Path(tomls, p, "task.toml").read_text(), re.M)
            for p in names
        }
        picked = {d: [p for p in names if found[p] and found[p][1] == d][:n] for d, n in quotas.items()}
        names = sorted(p for selected in picked.values() for p in selected)
        print("[launcher] selected " + ", ".join(f"{len(s)} {d}" for d, s in picked.items()), flush=True)
    names = names[: args.n_tasks]
    # local_dir writes real files: Harbor tars tests/ into the sandbox and HF cache symlinks would dangle.
    snapshot_download(
        repo, repo_type="dataset", revision=revision, allow_patterns=[f"{p}/**" for p in names], local_dir=target
    )
    for p in names:
        toml = target / p / "task.toml"
        # The grader's LLM judge key is optional, but `${VAR}` makes Harbor require it on the host.
        text = toml.read_text().replace('"${OPENAI_API_KEY}"', '"${OPENAI_API_KEY:-}"')
        # The task's input bucket is public: without this, the job's own HF token lands in every sandbox's environment,
        # where the agent can read it. The pre-agent download works anonymously.
        text = text.replace('HF_TOKEN = "${HF_TOKEN}"', 'HF_TOKEN = ""')
        # OpenEnv passes no memory override to Harbor, so the sandbox size comes from task.toml.
        text = re.sub(r"^memory_mb = .*$", f"memory_mb = {args.sandbox_memory_mb}", text, flags=re.M)
        # HF sandboxes enforce no network policy, and Harbor rejects a task asking for one (`network_mode='no-network'
        # is not supported`) rather than run it unenforced. The agent reaches the model through the network anyway.
        # Schema 1.3+ tasks (DeepSWE, SWE-bench Pro) set it per phase, as `network_mode` under [agent] and [verifier].
        if args.sandbox == "hf-sandbox":
            text = re.sub(r"^allow_internet = false$", "allow_internet = true", text, flags=re.M)
            text = re.sub(r'^network_mode = "no-network"$', 'network_mode = "public"', text, flags=re.M)
        # --docker-image replaces the task's own image too: the training split pins it by digest (113 characters), and
        # HF sandboxes reject labels over 100 (`Too big ... at labels.name`).
        if args.docker_image and "docker_image" in text:
            text = re.sub(r"^docker_image = .*$", f'docker_image = "{args.docker_image}"', text, flags=re.M)
        elif args.docker_image:
            text = re.sub(
                r"^\[environment\]$", f'[environment]\ndocker_image = "{args.docker_image}"', text, count=1, flags=re.M
            )
        toml.write_text(text)
    print(f"[launcher] prepared {len(names)} tasks in {target}", flush=True)
    return str(target)


def _openenv_revision() -> str:
    """The commit of the installed OpenEnv (pip's direct_url.json for a git install), else the pin above.

    The source checkout that provides `envs/` must match the installed package, so a venv moved to a newer OpenEnv
    needs no launcher change.
    """
    import importlib.metadata

    try:
        raw = importlib.metadata.distribution("openenv").read_text("direct_url.json")
        commit = (json.loads(raw or "{}").get("vcs_info") or {}).get("commit_id")
    except (importlib.metadata.PackageNotFoundError, ValueError):
        commit = None
    return commit or OPENENV_REVISION


# What the launchers need from the installed OpenEnv: the harness fixes they used to patch in at run time, merged in
# OpenEnv `main` 82faba6a, and the two fixes merged by 29c4287a. Each is a (module, marker in its source) pair;
# `require_openenv` checks them all at start.
OPENENV_REQUIRED = [
    ("rollout timeout (OPENENV_HARBOR_ROLLOUT_TIMEOUT_S)", "openenv.harbor.environment", "OPENENV_HARBOR_ROLLOUT_TIMEOUT_S"),
    ("pi maxTokens", "openenv.harbor.install_fixes", "PI_MAX_TOKENS"),
    ("ATIF reasoning tokens", "openenv.harbor.atif", "_with_reasoning_tokens"),
    ("Responses turn merge", "openenv.core.harness.capture.dialects.openai_responses", "_merge_split_assistant_turns"),
    (
        "Responses thinking switch (OPENENV_CAPTURE_RESPONSES_THINKING)",
        "openenv.core.harness.capture.dialects.openai_responses",
        "OPENENV_CAPTURE_RESPONSES_THINKING",
    ),
    ("hermes (InterceptHermes)", "openenv.harbor.install_fixes", "InterceptHermes"),
    ("DeepSeek Harness (OPENENV_DSH_*)", "openenv.harbor.seams", "OPENENV_DSH_EFFORT"),
    ("Oh My Pi (OPENENV_OMP_*)", "openenv.harbor.seams", "OPENENV_OMP_TOOLS"),
    ("Oh My Pi bundle install", "openenv.harbor.oh_my_pi", "BUNDLE_SHA256"),
    ("truncation-only context stop (#1706)", "openenv.core.harness.capture.server", "context_window_ran_out"),
    ("EnvClient.close() stops its loop", "openenv.core.env_client", "_stop_loop"),
    # Codex logs its tool-less compaction call as an agent step; without this every compacted rollout failed (#1790)
    ("ATIF steps of auxiliary calls (#1790)", "openenv.harbor.atif", "_drop_steps_of_aux_calls"),
    # CI configs copied into a task image no longer refuse the task for llm_url (training) rollouts (#1791)
    ("compose-only environment scan (#1791)", "openenv.harbor.ui_data", "_COMPOSE_TOP_KEYS"),
]


def require_openenv() -> None:
    """Stop at start unless the installed OpenEnv has every fix in `OPENENV_REQUIRED`.

    The launcher no longer patches those in, so an older OpenEnv (e.g. a venv built on the former pin 86a180e) would
    run without them: rollouts cut at 3 h, pi at its default maxTokens, hermes failing at install. Rebuild the venv on
    OPENENV_REVISION or later instead.
    """
    import importlib

    missing = []
    for label, module_name, marker in OPENENV_REQUIRED:
        try:
            source = pathlib.Path(importlib.import_module(module_name).__file__).read_text()
        except ImportError:
            source = ""
        if marker not in source:
            missing.append(label)
    if missing:
        raise RuntimeError(
            f"the installed OpenEnv lacks: {', '.join(missing)}. "
            f"Install OpenEnv {OPENENV_REVISION} or later (the PEP 723 header's pin; for SLURM, rebuild the venv)."
        )


def apply_runtime_patches(args: argparse.Namespace, harnesses: set[str]) -> None:
    """Set OpenEnv's switches for this job and patch in what neither OpenEnv nor Harbor has yet.

    `harnesses` are the harnesses the job runs; the patches for the others are not applied. Every patch is
    idempotent and replaces an installed file in one step (`write_patched`), so jobs sharing a venv can start together.
    """
    # Rollouts end on the agent timeout and the step limit, not on OpenEnv's own 3 h rollout timeout
    os.environ["OPENENV_HARBOR_ROLLOUT_TIMEOUT_S"] = "21600"
    # Unset, a Responses request decides (thinking on when it sends `reasoning`), which is what --thinking asks for
    if args.no_responses_thinking and not getattr(args, "thinking", False):
        os.environ["OPENENV_CAPTURE_RESPONSES_THINKING"] = "off"
    if args.sandbox == "hf-sandbox":
        # hf-sandbox cannot build a task's Dockerfile: the tasks pin a prebuilt image, or --docker-image replaces it
        patch_harbor_untar()
    patch_harbor_startup_timeouts()
    patch_openenv_proxy_host()
    patch_harbor_netlock()
    patch_harbor_apt_ipv4()
    if "pi" in harnesses:
        patch_harbor_pi_install()
    if "opencode" in harnesses:
        patch_harbor_opencode_install()
        patch_harbor_opencode_v2()
    if "deepseek-harness" in harnesses:
        if not args.deepseek_harness_effort:
            raise RuntimeError("deepseek-harness needs --deepseek-harness-effort")
        os.environ["OPENENV_DSH_EFFORT"] = args.deepseek_harness_effort
        os.environ["OPENENV_DSH_CONTEXT_WINDOW"] = str(args.max_model_len)
        os.environ["OPENENV_DSH_MAX_TOKENS"] = str(args.max_output_tokens)
    if "oh-my-pi" in harnesses:
        os.environ["OPENENV_OMP_TOOLS"] = args.oh_my_pi_tools
        os.environ["OPENENV_OMP_MAX_TOKENS"] = str(args.max_output_tokens)
        patch_openenv_omp_alpine()
    if "codex" in harnesses:
        patch_codex(args.max_model_len)


def write_patched(path: pathlib.Path, text: str) -> None:
    """Replace an installed file in one step: jobs starting together patch the same shared venv, and `write_text`
    empties the file first, so another job reading it then found its patch anchor 0 times and failed its assert."""
    if path.read_text() == text:
        return
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# oh-my-pi on Alpine: OpenEnv's omp bundle plus its own glibc (patch_openenv_omp_alpine)
OMP_ALPINE_BUNDLE_URL = (
    "https://huggingface.co/datasets/harness-hub/agent-bundles/resolve/main/omp-19.3.0-bun-1.4.4-linux-x64-alpine.tar.gz"
)
OMP_ALPINE_BUNDLE_SHA256 = "0033c3051c912773b9f01f012dcbf4b8fc4eee097bf34300e74af743db7350d1"


def patch_openenv_omp_alpine() -> None:
    """Install oh-my-pi on Alpine (musl) images from a bundle that carries its own glibc.

    OpenEnv's omp bundle is glibc-only and its npm fallback fails on musl: omp's native addon is built against glibc
    ("Supported platforms: ..."), so 10 of SWE-bench Pro hard 51's tasks (vuls, teleport, webclients on Alpine) never
    ran. The Alpine bundle is the same Bun 1.4.4 + omp 19.3.0 plus glibc 2.36's loader and libc, libm, libdl and
    libpthread: Bun's interpreter and the addons' RPATH point at /tmp/openenv-omp-glibc, linked to the bundle's glibc,
    so the image's libc is never used. Glibc images keep OpenEnv's own bundle. Remove once oh_my_pi.py does this.
    """
    import openenv.harbor.oh_my_pi as omp

    path = pathlib.Path(omp.__file__)
    text = path.read_text()
    if OMP_ALPINE_BUNDLE_SHA256 in text:
        return
    edits = [
        (
            """'[ -f /etc/alpine-release ] && { echo "omp bundle: glibc only" >&2; exit 4; }; '""",
            f"""'u="{{url}}"; s="{{sha256}}"; [ -f /etc/alpine-release ] && {{ u="{OMP_ALPINE_BUNDLE_URL}"; s="{OMP_ALPINE_BUNDLE_SHA256}"; }}; '""",
        ),
        ("""'curl -fsSL --retry 5 --retry-delay 3 -o "$f" "{url}"; '""", """'curl -fsSL --retry 5 --retry-delay 3 -o "$f" "$u"; '"""),
        ("""'[ "$h" = "{sha256}" ] || """, """'[ "$h" = "$s" ] || """),
        (
            """'tar -xzf "$f" -C "$BUN_INSTALL"; rm "$f"; omp --version'""",
            """'tar -xzf "$f" -C "$BUN_INSTALL"; rm "$f"; '
    'if [ -d "$BUN_INSTALL/glibc" ]; then ln -sfn "$BUN_INSTALL/glibc" /tmp/openenv-omp-glibc; fi; omp --version'""",
        ),
    ]
    for old, new in edits:
        assert text.count(old) == 1, "oh_my_pi.py's bundle install changed upstream: re-check the Alpine patch"
        text = text.replace(old, new)
    write_patched(path, text)


def patch_harbor_apt_ipv4() -> None:
    """Make Harbor's system-package installs use IPv4 and retry.

    Harbor installs what an agent needs and the image lacks (hermes: curl, git, ripgrep, xz) with a bare
    `apt-get update && apt-get install -y`. HF Sandboxes have no IPv6 route, and apt picked archive.ubuntu.com's IPv6
    addresses: `connect (101: Network is unreachable)`, exit 100 after ~260 s, and the attempt ended before the agent
    ran (hermes on Terminal-Bench 2.1, 2026-12-01). IPv4 only, 5 retries. A Harbor without that line is left as is.
    """
    import harbor.agents.installed.base as base

    path = pathlib.Path(base.__file__)
    text = path.read_text()
    if "Acquire::ForceIPv4" in text:
        return
    old = 'command = f"apt-get update && apt-get install -y {package_args}"'
    if text.count(old) != 1:
        print("[launcher] warning: harbor's apt install changed upstream; apt runs without the IPv4 patch", flush=True)
        return
    apt = "apt-get -o Acquire::ForceIPv4=true -o Acquire::Retries=5"
    new = f'command = f"{apt} update && {apt} install -y {{package_args}}"'
    write_patched(path, text.replace(old, new))


# Codex (`codex exec`, OpenAI's Codex CLI) behind OpenEnv's capture proxy. OpenEnv has a validated `codex` seam and Harbor
# a Codex agent, so there is no agent class, only two patches (`patch_codex`):
#
# - `patch_openenv_codex`: the seam passes Harbor a Codex config (written to $CODEX_HOME/config.toml) and a pinned
#   version. The config routes the model through a custom provider with WebSockets off: the built-in `openai` provider
#   first tries a Responses WebSocket 7 times (~6 s per rollout) before it falls back to HTTPS. Harbor fills in the
#   provider's `base_url` with the proxy URL. Compaction is pushed past the context window (it is an extra model call,
#   outside the rollout's turns), and the tools the model cannot use in a sandbox (web search, goals, sub-agents,
#   images, plugins, apps, browser and computer use, hooks) are off: the request carries `exec_command`, `write_stdin`
#   and `request_user_input`.
# - `patch_harbor_codex_install`: Harbor installs codex with nvm, Node 22 and npm in every sandbox, after an apt install
#   that fails in the training images (/tmp has mode 755). Codex is one static musl binary: the patched install
#   downloads the pinned release, checks its sha256 and puts it in /usr/local/bin, with `apply_patch` linked to it. Any
#   failure (no curl/wget/python3, not x86_64, a bad download) falls back to Harbor's install.
#
# Reasoning effort stays vLLM's default chat-template kwarg, as for pi: OpenEnv's Responses dialect turns codex's
# `reasoning.effort` into `enable_thinking` only. Edits: codex's model catalog only allows a freeform `apply_patch` tool,
# which the Responses dialect drops, so unknown model ids get codex's fallback prompt, which tells the model to run
# `apply_patch`. Codex intercepts the heredoc form before the shell; the argv form needs an `apply_patch` executable,
# which the images' login shells drop from PATH: hence the link in /usr/local/bin. Tested with codex 0.172.0.
CODEX_VERSION = "0.172.0"
# The release's static musl build (125 MB, one 321 MB binary, byte-identical to npm's @openai/codex-linux-x64 0.172.0)
CODEX_URL = (
    f"https://github.com/openai/codex/releases/download/rust-v{CODEX_VERSION}/codex-x86_64-unknown-linux-musl.tar.gz"
)
CODEX_SHA256 = "a2342a8f7f68f088be30620ccfe9cb84162c93a6b56177855961cda3ed6be392"
CODEX_PROVIDER = "intercept"


def codex_config(context_window: int) -> dict:
    """The Codex config.toml (as a dict) the seam hands Harbor; Harbor adds the provider's base_url."""
    return {
        "model_provider": CODEX_PROVIDER,
        "model_providers": {
            CODEX_PROVIDER: {
                "name": CODEX_PROVIDER,
                "env_key": "OPENAI_API_KEY",  # the capture session, from the seam's agent_env
                "wire_api": "responses",
                "supports_websockets": False,
            }
        },
        "model_context_window": context_window,
        "model_auto_compact_token_limit": 4 * context_window,  # never: the proxy ends the rollout at the window first
        "web_search": "disabled",
        "check_for_update_on_startup": False,
        "analytics": {"enabled": False},
        "agents": {"enabled": False},
        "features": {
            name: False
            for name in (
                "goals", "view_image", "image_generation", "apps", "plugins", "skill_search", "computer_use",
                "browser_use", "hooks", "shell_snapshot",
            )
        },
    }  # fmt: skip


def patch_openenv_codex(context_window: int) -> None:
    """Replace OpenEnv's `codex` seam with one that passes the config above and the pinned version."""
    import openenv.harbor.seams as seams

    path = pathlib.Path(seams.__file__)
    text = path.read_text()
    start = text.find('    "codex": Seam(\n')
    assert start >= 0, "seams.py has no codex seam: re-check the codex seam patch"
    end = text.index("    ),\n", start) + len("    ),\n")
    seam = (
        '    "codex": Seam(\n'
        '        name="codex",\n'
        '        status="validated",\n'
        '        dialect="openai_responses",\n'
        '        agent_env={"OPENAI_BASE_URL": "{base_url}/v1", "OPENAI_API_KEY": "{session}"},\n'
        "        # Launcher patch (codex_harness.py): custom provider without WebSockets, pinned version, trimmed tools\n"
        f"        kwargs=lambda base_url, session, model: {{\"version\": {CODEX_VERSION!r}, "
        f"\"config\": {codex_config(context_window)!r}}},\n"
        '        notes="Responses dialect: exercises a different transform than chat-completions.",\n'
        "    ),\n"
    )
    write_patched(path, text[:start] + seam + text[end:])


def patch_harbor_codex_install() -> None:
    """Install codex from the pinned static release binary first, Harbor's npm install only as the fallback."""
    import harbor.agents.installed.codex as codex

    path = pathlib.Path(codex.__file__)
    text = path.read_text()
    # A shared venv may hold an earlier version of this block (v1, without the apply_patch link): it is replaced
    fallback = '            self.logger.warning("codex: static binary install failed, falling back to npm")\n'
    start = text.find("        # Static codex binary (launcher patch_harbor_codex_install")
    if start >= 0:
        text = text[:start] + text[text.index(fallback, start) + len(fallback):]
    anchor = "    async def install(self, environment: BaseEnvironment) -> None:\n"
    assert text.count(anchor) == 1, "harbor's codex install changed upstream: re-check this patch"
    # `apply_patch` linked to the codex binary, which acts as apply_patch under that name. Codex puts such a link on
    # its shells' PATH itself, but exec_command runs `bash -lc` by default, and the images' /etc/profile resets PATH,
    # so `apply_patch '<patch>'` (the form codex's fallback prompt teaches) fails with `command not found`; only the
    # heredoc form, which codex intercepts before the shell, worked.
    script = (
        "set -eu; [ \"$(uname -m)\" = x86_64 ]; "
        f"if ! (command -v codex >/dev/null 2>&1 && codex --version 2>/dev/null | grep -q ' {CODEX_VERSION}$'); then "
        "d=$(mktemp -d /usr/local/lib/codex-install.XXXXXX); a=\"$d/codex.tar.gz\"; "
        f"if command -v curl >/dev/null 2>&1; then curl -fsSL --retry 5 --retry-delay 3 -o \"$a\" {CODEX_URL}; "
        f"elif command -v wget >/dev/null 2>&1; then wget -q -O \"$a\" {CODEX_URL}; "
        f"else python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' {CODEX_URL} \"$a\"; fi; "
        f"if command -v sha256sum >/dev/null 2>&1; then echo \"{CODEX_SHA256}  $a\" | sha256sum -c - >/dev/null; "
        "else [ \"$(python3 -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], \"rb\").read()).hexdigest())' \"$a\")\" "
        f"= {CODEX_SHA256} ]; fi; "
        "tar -xzf \"$a\" -C \"$d\"; install -m 755 \"$d/codex-x86_64-unknown-linux-musl\" /usr/local/bin/codex; "
        "rm -rf \"$d\"; fi; "
        "[ -e /usr/local/bin/apply_patch ] || ln -s \"$(command -v codex)\" /usr/local/bin/apply_patch; "
        "codex --version"
    )
    # The auth.json Harbor writes as the agent goes under the agent-owned CODEX_HOME, not /tmp: in the training images
    # /tmp has mode 755, so a non-root agent (`learner`) cannot create /tmp/codex-secrets. Harbor removes both as root.
    old_secrets = '    _REMOTE_CODEX_SECRETS_DIR = PurePosixPath("/tmp/codex-secrets")\n'
    new_secrets = '    _REMOTE_CODEX_SECRETS_DIR = PurePosixPath("/installed-agent/codex-home/.secrets")\n'
    text = text.replace(old_secrets, new_secrets)
    assert text.count(new_secrets) == 1, "harbor's codex secrets dir changed upstream: re-check this patch"
    install = (
        "        # Static codex binary (launcher patch_harbor_codex_install, v2: + apply_patch link)\n"
        + "        try:\n"
        + f"            await self.exec_as_root(environment, command={script!r})\n"
        + "            return\n"
        + "        except RuntimeError:\n"
        + "            self.logger.warning(\"codex: static binary install failed, falling back to npm\")\n"
    )
    write_patched(path, text.replace(anchor, anchor + install))


def patch_codex(context_window: int) -> None:
    patch_openenv_codex(context_window)
    patch_harbor_codex_install()


def patch_openenv_hermes() -> None:
    """Run hermes through OpenEnv's seam with the chat dialect and longer stream timeouts (evaluation only).

    OpenEnv's seam keeps its agent class, `InterceptHermes` (pinned hermes-agent release, `hermes --version`): Harbor's
    own class installs hermes-agent `main` and checks `hermes version`, which failed every rollout (exit 2, 2026-12-02).
    The key and base URL go through `agent_env`, so the grader's OPENAI_API_KEY is never touched (see seams.py's `Seam`).

    The capture proxy answers only once a turn is fully generated, so Hermes's stream watchdogs (120 s to the first
    Responses event, 120 s socket read, 180 s stale stream) killed every turn that took longer, which with thinking on is
    a long one: Hermes retried three times and ended the session. They get the agent timeout's order of magnitude.
    Training keeps OpenEnv's seam as it is.
    """
    import openenv.harbor.seams as seams

    path = pathlib.Path(seams.__file__)
    text = path.read_text()
    seam = (
        '    "hermes": Seam(\n'
        '        name="hermes",\n'
        '        status="untested",\n'
        '        import_path="openenv.harbor.install_fixes:InterceptHermes",\n'
        '        dialect="openai_chat",\n'
        '        model_fmt="openai/{model}",\n'
        '        agent_env={"OPENAI_API_KEY": "{session}", "OPENAI_BASE_URL": "{base_url}/v1",\n'
        '                   "HERMES_CODEX_TTFB_TIMEOUT_SECONDS": "1800", "HERMES_STREAM_READ_TIMEOUT": "1800",\n'
        '                   "HERMES_STREAM_STALE_TIMEOUT": "1800"},\n'
        '    ),\n'
    )
    if seam in text:
        return
    # OpenEnv's seam, or one an earlier version of this patch wrote into a shared venv: replaced
    start = text.find('    "hermes": Seam(\n')
    assert start >= 0, "seams.py has no hermes seam: re-check the hermes seam patch"
    end = text.index("    ),\n", start) + len("    ),\n")
    write_patched(path, text[:start] + seam + text[end:])


def patch_harbor_startup_timeouts() -> None:
    """Give an HF sandbox 15 min to start, and the agent install 20 min, instead of 2 and 6.

    Harbor's hf_sandbox backend calls `Sandbox.create` without `start_timeout`, so the hub's 120 s default applies,
    counted over scheduling and pulling the task image; then every agent gets 360 s (`DEFAULT_SETUP_TIMEOUT_SEC`) to
    install itself, pi downloading Node and its npm package. With many sandboxes starting at once (a 51-task eval next to
    three 32-rollout trainings), 13 of 18 TB2.1 tasks failed with "did not become ready within 120s", and 15 of 51
    SWE-bench Pro tasks with that or "Agent setup timed out after 360.0 seconds". A sandbox that still misses the start
    limit is cancelled by the hub, so nothing is orphaned.
    """
    import harbor.agents.base as agents_base
    import harbor.environments.hf_sandbox as hf_sandbox

    for module, old, new in (
        (
            hf_sandbox,
            "            forward_hf_token=self._forward_hf_token,\n        )\n",
            "            forward_hf_token=self._forward_hf_token,\n            start_timeout=900.0,\n        )\n",
        ),
        (agents_base, "DEFAULT_SETUP_TIMEOUT_SEC: ClassVar[float] = 360.0\n", "DEFAULT_SETUP_TIMEOUT_SEC: ClassVar[float] = 1200.0\n"),
    ):
        path = pathlib.Path(module.__file__)
        text = path.read_text()
        if new in text:
            continue
        assert text.count(old) == 1, f"{path.name} changed upstream: re-check the Harbor startup timeout patch"
        write_patched(path, text.replace(old, new))


def patch_harbor_opencode_v2() -> None:
    """Run OpenCode 2 with its own command line: Harbor 0.25 builds OpenCode 1's.

    The image ships OpenCode 2 (`@opencode/cli`), the version of the final evaluation. Harbor's command,
    `opencode --model=M run --format=json ... --dangerously-skip-permissions -- <instruction>`, makes it print its help
    and exit 1 (`Unrecognized flag: --model in command opencode`): in V2 `--model` belongs to `run`, and
    `--dangerously-skip-permissions` became `--auto`. `--standalone` runs a private server, since a fresh sandbox has no
    background service to connect to.
    """
    import harbor.agents.installed.opencode as opencode

    path = pathlib.Path(opencode.__file__)
    text = path.read_text()
    for old, new in (
        (
            'f"opencode --model={shlex.quote(self._execution_model_name())} run --format=json "',
            'f"opencode run --standalone --model={shlex.quote(self._execution_model_name())} --format=json "',
        ),
        ('f"--dangerously-skip-permissions -- {escaped_instruction} "', 'f"--auto -- {escaped_instruction} "'),
        # Task images without opencode get it installed per sandbox: V2, pinned as in termgrade-base.Dockerfile,
        # not V1's `opencode-ai@latest`, which the V2 command line above makes exit 1
        ('f"npm i -g opencode-ai{version_spec} && "', 'f"npm i -g @opencode/cli@2.2.7 && "'),
    ):
        if new in text:
            continue
        assert text.count(old) == 1, "harbor's opencode run command changed upstream: re-check this patch"
        text = text.replace(old, new)
    write_patched(path, text)


def patch_harbor_opencode_install() -> None:
    """Skip Harbor's opencode install when the image already has opencode.

    Harbor reinstalls nvm, Node and `opencode-ai@latest` in every sandbox, downloading from GitHub, nodejs.org and npm.
    Many sandboxes starting at once get throttled: at 160, 99-100% of opencode setups timed out. With an image that
    preinstalls opencode (see examples/async_grpo_harbor/opencode.Dockerfile), the install returns at once. Without
    it, opencode's version check fails and Harbor installs as before.
    """
    import harbor.agents.installed.opencode as opencode

    path = pathlib.Path(opencode.__file__)
    text = path.read_text()
    anchor = "    async def install(self, environment: BaseEnvironment) -> None:\n"
    skip = (
        "        try:\n"
        "            await self.exec_as_agent(environment, command=self.get_version_command())\n"
        "            return  # preinstalled in the image\n"
        "        except RuntimeError:\n"
        "            pass  # not in the image (Harbor raises on a failed command): install as before\n"
    )
    if skip in text:
        return
    assert text.count(anchor) == 1, "harbor's opencode install changed upstream: re-check this patch"
    write_patched(path, text.replace(anchor, anchor + skip))


def patch_harbor_pi_install() -> None:
    """Skip Harbor's pi install when the image already has pi, as for opencode and hermes.

    Harbor reinstalls nvm, Node and pi in every sandbox. In images built with the harnesses
    preinstalled they are, and those tasks run the agent as `learner`, who cannot write the shared npm prefix, so the
    reinstall would fail there. Without pi in the image, the version check fails and Harbor installs as before.
    """
    import harbor.agents.installed.pi as pi

    path = pathlib.Path(pi.__file__)
    text = path.read_text()
    anchor = "    async def install(self, environment: BaseEnvironment) -> None:\n"
    skip = (
        "        try:\n"
        "            await self.exec_as_agent(environment, command=self.get_version_command())\n"
        "            return  # preinstalled in the image\n"
        "        except RuntimeError:\n"
        "            pass  # not in the image (Harbor raises on a failed command): install as before\n"
    )
    if skip not in text:
        assert text.count(anchor) == 1, "harbor's pi install changed upstream: re-check this patch"
        text = text.replace(anchor, anchor + skip)
    write_patched(path, text)


def patch_openenv_proxy_host() -> None:
    """Hand the agent the capture proxy's public host as `OPENENV_PROXY_HOST`, for `patch_harbor_netlock`.

    The host is the only one a locked sandbox may still resolve. Each harness learns the proxy URL its own way (a
    kwarg, a config file, an env var), so it is read here, where OpenEnv builds every trial from the one URL.
    """
    import openenv.harbor.rollout as rollout

    path = pathlib.Path(rollout.__file__)
    text = path.read_text()
    old = "        env=agent_env,\n"
    new = (
        "        env={**(agent_env or {}), "
        "\"OPENENV_PROXY_HOST\": intercept_url.split(\"://\", 1)[-1].split(\"/\", 1)[0].split(\":\", 1)[0]},\n"
    )
    if new not in text:
        assert text.count(old) == 1, "openenv's trial config changed upstream: re-check this patch"
        text = text.replace(old, new)
    write_patched(path, text)


def patch_harbor_netlock() -> None:
    """Cut a sandbox off from the internet once its agent is installed, except for the capture proxy.

    Only in images that ask for it with /etc/openenv-netlock. Their tasks come from public
    GitHub PRs, so an agent online could install the fixed release instead of solving the task. HF sandboxes cannot
    enforce a task's `network_mode = "no-network"` (Harbor rejects the task) and the agent needs the proxy anyway, so
    as root, after the install: pin the proxy's addresses in /etc/hosts and point DNS at nothing. pip, npm, git and
    curl then fail to resolve any other host, and an agent running as `learner` cannot undo it. A raw IP still gets
    through. A sandbox where the lock fails (or still resolves pypi.org) fails its setup, so a broken lock shows.
    """
    import harbor.agents.installed.base as base

    path = pathlib.Path(base.__file__)
    text = path.read_text()
    anchor = "                    pass  # Version detection is best-effort\n"
    lock = (
        "        # Network lock (see the launcher's patch_harbor_netlock)\n"
        "        host = self._extra_env.get(\"OPENENV_PROXY_HOST\")\n"
        "        if host:\n"
        "            h = shlex.quote(host)\n"
        "            await self.exec_as_root(\n"
        "                environment,\n"
        "                command=(\n"
        "                    \"[ -f /etc/openenv-netlock ] || exit 0; set -eu; \"\n"
        "                    f\"ips=$(getent ahostsv4 {h} | awk '{{print $1}}' | sort -u); [ -n \\\"$ips\\\" ]; \"\n"
        "                    f\"for ip in $ips; do echo \\\"$ip {h}\\\" >> /etc/hosts; done; \"\n"
        "                    \"printf 'nameserver 127.0.0.1\\\\n' > /etc/resolv.conf; \"\n"
        "                    f\"getent hosts {h} > /dev/null; \"\n"
        "                    \"if getent hosts pypi.org > /dev/null; then echo 'network lock failed' >&2; exit 1; fi\"\n"
        "                ),\n"
        "            )\n"
    )
    if lock not in text:
        assert text.count(anchor) == 1, "harbor's agent setup changed upstream: re-check this patch"
        text = text.replace(anchor, anchor + lock)
    write_patched(path, text)


def patch_harbor_untar() -> None:
    """Make Harbor's remote untar skip restoring file owners, which HF sandboxes refuse (`Cannot change ownership`).

    Harbor packs uploads with the host's uid and untars them as root, so every verifier upload fails there. Remove
    once `remote_unpack_command` in harbor/environments/tar_transfer.py passes `--no-same-owner` upstream.
    """
    import harbor.environments.tar_transfer as tar_transfer

    path = pathlib.Path(tar_transfer.__file__)
    text = path.read_text()
    if "--no-same-owner" not in text:
        write_patched(path, text.replace("tar -xzf ", "tar --no-same-owner -xzf "))


def main() -> None:
    args, forwarded = parse_args()
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    data_root = pathlib.Path(args.data_root)
    mounted = data_root.is_dir()
    if not mounted:
        print(f"[launcher] WARNING {data_root} is not a directory, so no bucket is mounted: checkpoints", flush=True)
        print("[launcher] WARNING and logs will NOT survive this job.", flush=True)
        data_root = pathlib.Path("./out")
    # One folder per job: jobs sharing a bucket would otherwise truncate each other's logs, including the server log
    # each launcher reads its public proxy URL from.
    logs = data_root / "logs" / (os.environ.get("JOB_ID") or os.environ.get("HF_JOB_ID") or "local")
    logs.mkdir(parents=True, exist_ok=True)
    if mounted:
        # HF_HOME stays on local disk: gradio downloads its tunnel binary there and must execute it, which a mounted
        # bucket does not allow. Only the trackio database goes to the bucket, one per job like the logs: jobs writing
        # one SQLite file over the mount at the same time lose rows.
        os.environ.setdefault("TRACKIO_DIR", str(data_root / "trackio" / logs.name))

    if args.expose == "cloudflare" and shutil.which("cloudflared") is None:
        # The image ships no cloudflared; OpenEnv looks it up on PATH. Local disk: the bucket mount is not executable.
        binary = pathlib.Path("bin/cloudflared").resolve()
        binary.parent.mkdir(exist_ok=True)
        # The bucket keeps a copy: GitHub's release downloads time out now and then, failing the whole job
        cached = data_root / "bin" / "cloudflared"
        if not cached.exists():
            cached.parent.mkdir(parents=True, exist_ok=True)
            # One partial file per process: jobs starting together each download, and the last rename wins
            partial = cached.with_name(f"cloudflared.partial-{os.getpid()}")
            urllib.request.urlretrieve(
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", partial
            )
            os.replace(partial, cached)  # a failed download never leaves a broken copy
        shutil.copy(cached, binary)
        binary.chmod(0o755)
        os.environ["PATH"] = f"{binary.parent}{os.pathsep}{os.environ['PATH']}"
    for tool in ("openenv", "vllm", "git"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"`{tool}` is not on PATH; the PEP 723 dependencies did not install")
    if args.sandbox == "e2b" and not os.environ.get("E2B_API_KEY"):
        raise RuntimeError("sandbox is e2b but E2B_API_KEY is unset; pass it with --secrets E2B_API_KEY")
    require_openenv()
    # The harnesses this job runs: --eval-harnesses, and those an --eval-checkpoints entry names after `@`
    harnesses = set((args.eval_harnesses if args.eval_checkpoints else args.harness).split(","))
    harnesses |= {h for entry in args.eval_checkpoints or [] for h in entry.partition("@")[2].split(",") if h}
    apply_runtime_patches(args, harnesses)
    if "hermes" in harnesses:
        patch_openenv_hermes()
    args.split = stage_tasks(args, data_root, pathlib.Path("tasks").resolve())
    # --also-eval: each benchmark's tasks in a folder of their own
    args.benches = [args]
    for i, spec in enumerate(args.also_eval, 1):
        bench = argparse.Namespace(**{**vars(args), **json.loads(spec)})
        bench.split = stage_tasks(bench, data_root, pathlib.Path(f"tasks-{i}").resolve())
        args.benches.append(bench)
    n_gpu = len(
        [
            line
            for line in subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.splitlines()
            if line.strip()
        ]
    )
    # Evaluation serves the policy only; training also runs the trainer, on its own GPU unless colocated.
    needed = 1 if args.eval_checkpoints else len({args.vllm_device, args.train_device})
    if n_gpu < needed:
        raise RuntimeError(
            f"needs {needed} GPU(s) (engine + trainer on one host) but sees {n_gpu}; try --flavor h200x2"
        )
    if not args.eval_checkpoints and needed == 1 and args.weight_transfer != "ipc":
        raise RuntimeError("vLLM and the trainer share a GPU, which NCCL cannot do: pass --weight-transfer ipc")

    # The pinned wheel omits harbor_env.harness; import it from the matching source checkout.
    source = data_root / f"openenv-{uuid.uuid4().hex}"
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "fetch",
            "--depth=1",
            "https://github.com/huggingface/OpenEnv.git",
            _openenv_revision(),
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(source), "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
    env_path = str(source.resolve() / "envs")
    if os.environ.get("PYTHONPATH"):
        env_path += os.pathsep + os.environ["PYTHONPATH"]

    if args.eval_checkpoints:
        sys.exit((run_eval_lora if args.eval_lora else run_eval)(args, data_root, env_path))

    server_log = logs / "openenv-server.log"
    public_proxy = start_harbor_server(args, server_log)
    if args.tunnel_check_s > 0:
        threading.Thread(target=supervise_tunnel, args=(args, server_log, args.tunnel_check_s), daemon=True).start()

    vllm_url = f"http://127.0.0.1:{args.vllm_port}"
    vllm_log = logs / "vllm.log"
    vllm_cmd = [
        "vllm", "serve", args.model,
        "--host", "0.0.0.0",
        "--port", str(args.vllm_port),
        "--trust-remote-code",
        "--max-model-len", str(args.max_model_len),
        "--enable-auto-tool-choice",
        "--tool-call-parser", args.tool_call_parser,
        "--reasoning-parser", args.reasoning_parser,
        "--default-chat-template-kwargs", '{"enable_thinking": false}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode", "processed_logprobs",
        "--weight-transfer-config", f'{{"backend":"{args.weight_transfer}"}}',
    ]  # fmt: skip
    if args.gpu_memory_utilization is not None:
        vllm_cmd += ["--gpu-memory-utilization", str(args.gpu_memory_utilization)]
    vllm_env = {"CUDA_VISIBLE_DEVICES": args.vllm_device, "VLLM_SERVER_DEV_MODE": "1"}
    if args.weight_transfer == "ipc":
        vllm_env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # the IPC handles arrive pickled over HTTP
    proc = _spawn(vllm_cmd, vllm_log, env=vllm_env)
    wait_for_vllm(vllm_url, proc, vllm_log)

    if not args.skip_warm:
        warm_sandbox_template(args, vllm_url, logs)

    script = pathlib.Path("async_grpo_harbor.py")
    print(f"[launcher] fetching {args.train_script_url}", flush=True)
    try:
        urllib.request.urlretrieve(args.train_script_url, script)
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"could not download the training script from {args.train_script_url}: {exc}") from exc

    stamp = os.environ.get("HF_JOB_ID") or os.environ.get("JOB_ID") or "local"
    run_name = f"{args.model.split('/')[-1]}-{args.harness}-{stamp}-{uuid.uuid4().hex[:8]}"
    cmd = [
        sys.executable, str(script),
        "--server", f"http://127.0.0.1:{args.server_port}",
        "--vllm-url", vllm_url,
        "--model", args.model,
        "--split", args.split,
        "--harness", args.harness,
        "--sandbox", args.sandbox,
        "--max-inflight", str(args.max_inflight),
        "--weight-transfer", args.weight_transfer,
        *(["--n-tasks", str(args.n_tasks)] if args.n_tasks else []),
        "--run-name", run_name,
        "--output-dir", str(data_root / "runs" / run_name),
        *forwarded,
    ]  # fmt: skip
    print(f"[launcher] proxy {public_proxy}  (what the sandboxed agent calls)", flush=True)
    print(f"[launcher] train {' '.join(cmd)}", flush=True)
    rc = _spawn(cmd, None, env={"CUDA_VISIBLE_DEVICES": args.train_device, "PYTHONPATH": env_path}).wait()
    print(f"[launcher] training exited {rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    try:
        main()
    finally:
        _cleanup()
        sys.stdout.flush()
