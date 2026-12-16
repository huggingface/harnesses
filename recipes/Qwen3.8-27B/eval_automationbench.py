# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "vllm==0.25.1",
#     "flashinfer-jit-cache==0.6.13",
#     "flash-linear-attention",
#     "transformers>=5.2",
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
# The same vLLM stack as launcher_eval.py: vllm 0.25.1 pins flashinfer 0.6.13, whose JIT cache comes from FlashInfer's
# own index, and flash-linear-attention gives Qwen3.5-family models their fast linear-attention path.
"""Zapier AutomationBench on a base model and its LoRA checkpoints, within a time budget, resumably.

One vLLM serves the base and every adapter (each under its own name, as in launcher_eval.py). AutomationBench's own
agent loop runs against it: its 47 simulated apps are plain Python, so there are no sandboxes. Its runner saves results
only when a run ends, so each domain's tasks run in chunks (`--skip`/`--num-examples`), each written as soon as it
finishes: a job that hits its budget keeps every finished chunk, and the next job with the same arguments runs only the
missing ones. Results land in `eval/<label>_automationbench/`: `chunks/<domain>-<start>.json` (AutomationBench's export,
one record per task with `score`, the fraction of assertions met, and `passed`, all of them met) and `summary.json`.

    hf jobs uv run --flavor h200 --image huggingface/trl --secrets HF_TOKEN --timeout 1h \
        --volume hf://buckets/<your user>/<bucket>:/outputs eval_automationbench.py -- \
        --model Qwen/Qwen3.8-27B --checkpoints base /outputs/runs/<run>/checkpoint-50 --per-domain 20 \
        --vllm-extra-args="--language-model-only --max-num-seqs 64"

`--vllm-url` uses a server that is already running instead of starting one (e.g. to test the pipeline locally).
"""

import argparse
import glob
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


AUTOMATIONBENCH_REPO = "https://github.com/zapier/AutomationBench.git"
AUTOMATIONBENCH_COMMIT = "4a8e1061254004d9dac807054eed33fad7d1ff14"
DOMAINS = ("sales", "marketing", "operations", "support", "finance", "hr")  # the public scored set, 100 tasks each
TAG = "automationbench"


def label(checkpoint: str, model: str, data_root: pathlib.Path) -> str:
    """The eval folder prefix and served name, as launcher_eval.py names them: the base by its id, an adapter by its
    path under the data root (`runs_<run>_checkpoint-N`)."""
    if checkpoint == "base":
        return re.sub(r"[^\w.-]+", "_", model)
    path = pathlib.Path(checkpoint).resolve()
    return re.sub(r"[^\w.-]+", "_", str(path.relative_to(data_root.resolve())))


def install_automationbench(source: pathlib.Path) -> pathlib.Path:
    """AutomationBench at the pinned commit, in its own Python 3.13 venv, from its lockfile: its dependencies are
    unpinned (`verifiers>=0.2.0`), and the newest verifiers no longer has the modules it imports. Returns `auto-bench`."""
    venv = source / ".venv"
    if not (venv / "bin" / "auto-bench").exists():
        if not source.exists():
            subprocess.run(["git", "clone", "-q", AUTOMATIONBENCH_REPO, str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "-q", AUTOMATIONBENCH_COMMIT], check=True)
        subprocess.run(["uv", "sync", "-q", "--frozen", "--no-dev", "--python", "3.13"], cwd=source, check=True)
    return venv / "bin" / "auto-bench"


def serve(args: argparse.Namespace, adapters: dict[str, str], log: pathlib.Path) -> subprocess.Popen:
    """vLLM with the base under `--model` and each adapter under its label, thinking off unless `--thinking`."""
    cmd = [
        "vllm", "serve", args.model, "--host", "127.0.0.1", "--port", "8000", "--trust-remote-code",
        "--max-model-len", str(args.max_model_len), "--enable-auto-tool-choice",
        "--tool-call-parser", args.tool_call_parser, "--reasoning-parser", args.reasoning_parser,
    ]  # fmt: skip
    if not args.thinking:
        cmd += ["--default-chat-template-kwargs", '{"enable_thinking": false}']
    if adapters:
        rank = max(json.loads((pathlib.Path(p) / "adapter_config.json").read_text())["r"] for p in adapters.values())
        cmd += ["--enable-lora", "--max-lora-rank", str(rank), "--max-loras", str(len(adapters))]
        cmd += ["--lora-modules", *(f"{name}={path}" for name, path in adapters.items())]
    cmd += shlex.split(args.vllm_extra_args)
    print(f"[automationbench] {shlex.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)


def wait_for(url: str, proc: subprocess.Popen | None, log: pathlib.Path, deadline_s: float = 1200.0) -> None:
    started = time.monotonic()
    while time.monotonic() - started < deadline_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM exited {proc.returncode}\n{log.read_text(errors='replace')[-2000:]}")
        try:
            urllib.request.urlopen(f"{url}/models", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise RuntimeError(f"no server at {url} after {deadline_s:.0f}s")


def run_chunk(auto_bench: pathlib.Path, url: str, served: str, domain: str, start: int, size: int, out: pathlib.Path,
              args: argparse.Namespace, deadline: float) -> str:
    """One `auto-bench` run over tasks [start, start + size) of a domain; its export is moved into place only when
    complete, so a file under chunks/ is always a finished chunk."""
    if out.exists():
        return "done before"
    if time.monotonic() > deadline:
        return "skipped: budget spent"
    partial = out.with_suffix(".partial.json")
    cmd = [
        str(auto_bench), "--model", served, "--base-url", f"{url}", "--api-key", "EMPTY", "--domains", domain,
        "--skip", str(start), "--num-examples", str(size), "--max-steps", str(args.max_steps), "--toolset", "api",
        "--max-concurrent", str(size), "--export-json", str(partial), "--no-ensure-complete",
    ]  # fmt: skip
    log = out.with_suffix(".log")
    try:
        subprocess.run(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, timeout=max(1.0, deadline - time.monotonic()), check=True)
    except subprocess.TimeoutExpired:
        return "cut: budget spent"
    except subprocess.CalledProcessError as e:
        return f"failed ({e.returncode}), see {log}"
    partial.rename(out)
    return "done"


def summarize(folder: pathlib.Path, expected: int) -> dict:
    """Pass rate (all assertions met) and partial credit over the graded tasks, overall and per domain."""
    per_domain = {}
    tasks = []
    for chunk in sorted((folder / "chunks").glob("*.json")):
        if chunk.name.endswith(".partial.json"):
            continue
        domain = chunk.name.rsplit("-", 1)[0]
        rows = json.loads(chunk.read_text())["tasks"]
        per_domain.setdefault(domain, []).extend(rows)
        tasks.extend(rows)

    def stats(rows: list[dict]) -> dict:
        solved = [r for r in rows if r["passed"]]
        return {
            "graded": len(rows),
            "pass_at_1": sum(r["passed"] for r in rows) / len(rows) if rows else None,
            "partial_credit": sum(r["score"] for r in rows) / len(rows) if rows else None,
            "mean_tool_calls_solved": sum(r["num_tool_calls"] for r in solved) / len(solved) if solved else None,
        }

    overall = {**stats(tasks), "coverage": len(tasks) / expected if expected else 0.0}
    return {"benchmark": TAG, "overall": overall, "harnesses": {}, "domains": {d: stats(r) for d, r in per_domain.items()}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="the base model id")
    p.add_argument("--checkpoints", nargs="+", default=["base"], help="`base`, adapter folders and/or run folders (globs)")
    p.add_argument("--max-checkpoints", type=int, default=None, help="at most this many not fully evaluated, oldest first")
    p.add_argument("--data-root", default="/outputs")
    p.add_argument("--per-domain", type=int, default=100, help="first N tasks of each of the 6 domains")
    # A chunk is saved only once all its tasks end, so small chunks lose little to the budget cut; many run at once
    p.add_argument("--chunk", type=int, default=2, help="tasks per auto-bench run, the unit saved and resumed")
    p.add_argument("--parallel", type=int, default=60, help="auto-bench runs at once, each running its chunk's tasks concurrently")
    p.add_argument("--budget-minutes", type=float, default=50.0, help="no chunk runs past this, counted from start")
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--tool-call-parser", default="qwen3_xml")
    p.add_argument("--reasoning-parser", default="qwen3")
    p.add_argument("--thinking", action="store_true", help="keep the chat template's thinking default")
    p.add_argument("--vllm-extra-args", default="")
    p.add_argument("--vllm-url", default="", help="an OpenAI-compatible server already running; no vLLM is started")
    args = p.parse_args([a for a in sys.argv[1:] if a != "--"])
    deadline = time.monotonic() + args.budget_minutes * 60

    data_root = pathlib.Path(args.data_root)
    # A run folder stands for its checkpoints, in step order, as in launcher_eval.py: those whose adapter weights have
    # arrived. Fully evaluated ones are left out, so a scheduled listener only takes the new ones.
    checkpoints = []
    for entry in args.checkpoints:
        for path in sorted(glob.glob(entry)) or [entry]:
            found = sorted(pathlib.Path(path).glob("checkpoint-*"), key=lambda c: int(c.name.rsplit("-", 1)[1]))
            checkpoints += [str(c) for c in found if (c / "adapter_model.safetensors").exists()] if found else [path]
    todo = []
    for checkpoint in checkpoints:
        summary = data_root / "eval" / f"{label(checkpoint, args.model, data_root)}_{TAG}" / "summary.json"
        if summary.exists() and json.loads(summary.read_text())["overall"]["coverage"] >= 1:
            print(f"[automationbench] {checkpoint} already evaluated, skipping ({summary})", flush=True)
            continue
        todo.append(checkpoint)
    todo = todo[: args.max_checkpoints]
    if not todo:
        return
    labels = {label(c, args.model, data_root): c for c in todo}
    adapters = {name: c for name, c in labels.items() if c != "base"}
    work = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / "automationbench"
    work.mkdir(parents=True, exist_ok=True)
    auto_bench = install_automationbench(work / "AutomationBench")

    vllm = None
    url = args.vllm_url.rstrip("/")
    # On the bucket, as launcher_eval.py keeps its own: the job's disk is gone once it ends
    vllm_log = data_root / "eval" / "logs" / (os.environ.get("JOB_ID") or os.environ.get("HF_JOB_ID") or "local") / "automationbench-vllm.log"
    vllm_log.parent.mkdir(parents=True, exist_ok=True)
    if not url:
        url = "http://127.0.0.1:8000/v1"
        vllm = serve(args, adapters, vllm_log)
    try:
        wait_for(url, vllm, vllm_log)
        left = (deadline - time.monotonic()) / 60
        print(f"[automationbench] server ready at {url}, {args.budget_minutes - left:.1f} min in, {left:.1f} min left for tasks", flush=True)
        jobs = []
        for name in labels:
            served = name if name in adapters else args.model
            folder = data_root / "eval" / f"{name}_{TAG}"
            (folder / "chunks").mkdir(parents=True, exist_ok=True)
            for domain in DOMAINS:
                for start in range(0, args.per_domain, args.chunk):
                    size = min(args.chunk, args.per_domain - start)
                    jobs.append((name, served, domain, start, size, folder / "chunks" / f"{domain}-{start:03d}.json"))
        with ThreadPoolExecutor(args.parallel) as pool:
            futures = {pool.submit(run_chunk, auto_bench, url, served, d, s, n, out, args, deadline): (name, out.name)
                       for name, served, d, s, n, out in jobs}  # fmt: skip
            for future, (name, chunk) in futures.items():
                print(f"[automationbench] {name} {chunk}: {future.result()}", flush=True)
        for name in labels:
            folder = data_root / "eval" / f"{name}_{TAG}"
            summary = summarize(folder, args.per_domain * len(DOMAINS))
            (folder / "summary.json").write_text(json.dumps(summary, indent=2))
            o = summary["overall"]
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
            print(f"[automationbench] {name}: pass@1 {fmt(o['pass_at_1'])}  partial credit {fmt(o['partial_credit'])}  "
                  f"coverage {o['coverage']:.2f} ({o['graded']} tasks)", flush=True)  # fmt: skip
    finally:
        if vllm is not None:
            os.killpg(vllm.pid, 15)


if __name__ == "__main__":
    main()
