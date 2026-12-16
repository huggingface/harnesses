# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "transformers[kernels]==5.25.1",
#     "vllm==0.35.0",
#     "openenv @ git+https://github.com/huggingface/OpenEnv.git@d217bc8760a5e1cc2ad6f09116a385f931fc665d",
#     "harbor==0.25.0",
#     "huggingface_hub==2.6.0",
#     "peft>=0.18.0",
#     "sentencepiece",
#     "gradio",
# ]
# ///

"""Evaluate pi with the base model, a bucket checkpoint or the reference LoRA.

Merge the adapter into the patched model on CPU. Route all turns of a task to one
GPU so they can share the KV cache. Store graded pairs as they finish and retry
infrastructure failures. The default benchmark is Terminal-Bench 2.1.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODEL_ID = "Nanbeige/Nanbeige4.3-3B"
DEFAULT_MODEL_REVISION = "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"
OPENENV_REVISION = "d217bc8760a5e1cc2ad6f09116a385f931fc665d"
TB21_DEFAULT_SPLIT = "harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb"
SBP_DEFAULT_SPLIT = "burtenshaw/swebench-pro-v2-hard51-harbor@c2b27c1d5352ff1b48ace773750aa8204dde002a"
MIN_COVERAGE = 0.97

_children: list[subprocess.Popen] = []


def _spawn(cmd: list[str], log_path: pathlib.Path, env: dict[str, str] | None = None) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        stdout=open(log_path, "w", encoding="utf-8"),
        stderr=subprocess.STDOUT,
        env={**os.environ, **(env or {})},
        start_new_session=True,
    )
    _children.append(proc)
    return proc


def _stop_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def _cleanup() -> None:
    for proc in reversed(list(_children)):
        _stop_process(proc)


def _http_ok(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _http_json_has(url: str, key: str, timeout: float = 15.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return key in json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False


def _published_url(log: pathlib.Path, capture_port: int) -> str | None:
    if not log.exists():
        return None
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(encoding="utf-8", errors="replace"))
    found = re.findall(rf"capture\s+:{capture_port}\s+->\s+(https://\S+)", text)
    return found[-1].rstrip(".,") if found else None


def _wait_proxy(log: pathlib.Path, capture_port: int, proc: subprocess.Popen, deadline_s: float = 300.0) -> str:
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline_s and proc.poll() is None:
        url = _published_url(log, capture_port)
        if url and _http_json_has(f"{url}/health", "status"):
            return url
        time.sleep(4)
    tail = log.read_text(encoding="utf-8", errors="replace")[-1200:] if log.exists() else ""
    raise RuntimeError(f"Capture proxy :{capture_port} failed to come up:\n{tail}")


def _venv_bin(name: str) -> str:
    cand = pathlib.Path(sys.executable).parent / name
    return str(cand) if cand.is_file() else (shutil.which(name) or name)


def _start_harbor_server(
    split_dir: str,
    server_port: int,
    capture_port: int,
    expose: str,
    max_model_len: int,
    max_output_tokens: int,
    max_envs: int,
    trials_dir: pathlib.Path,
    log: pathlib.Path,
) -> tuple[subprocess.Popen, str]:
    tries = [expose, expose, "gradio"] if expose == "cloudflare" else [expose]
    for idx, mode in enumerate(tries):
        trials_dir.mkdir(parents=True, exist_ok=True)
        proc = _spawn(
            [
                _venv_bin("openenv"),
                "harbor",
                "serve",
                "--dataset",
                split_dir,
                "--port",
                str(server_port),
                "--capture-port",
                str(capture_port),
                "--expose",
                mode,
                "--max-output-tokens",
                str(max_output_tokens),
            ],
            log,
            env={
                "MAX_CONCURRENT_ENVS": str(max_envs),
                "OPENENV_HARBOR_TRIALS_DIR": str(trials_dir.resolve()),
                "OPENENV_MAX_MODEL_LEN": str(max_model_len),
                "HARBOR_SANDBOX_THREADS": "128",
            },
        )
        try:
            url = _wait_proxy(log, capture_port, proc)
            return proc, url
        except RuntimeError:
            _stop_process(proc)
            if proc in _children:
                _children.remove(proc)
            if idx == len(tries) - 1:
                raise
            time.sleep(10)
    raise AssertionError("unreachable")


def prepare_eval_split(
    split: str, *, n_tasks: int, memory_mb: int, data_root: pathlib.Path, target: pathlib.Path
) -> str:
    """Download & normalize a Hub Harbor benchmark split (TB 2.1 or SWE-bench Pro) for HF Sandbox."""
    from huggingface_hub import HfApi, snapshot_download

    sel = [split, n_tasks, memory_mb, "nb43-eval-v1"]
    archive = data_root / "task-archives" / f"eval-{hashlib.sha1(json.dumps(sel).encode()).hexdigest()[:12]}.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    if archive.exists():
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")
        return str(target)

    repo, _, rev = split.partition("@")
    rev = rev or None
    names = sorted(
        e.path for e in HfApi().list_repo_tree(repo, path_in_repo="tasks", repo_type="dataset", revision=rev)
    )[:n_tasks]
    if len(names) != n_tasks:
        raise ValueError(f"Expected {n_tasks} benchmark tasks, found {len(names)}")
    snapshot_download(
        repo, repo_type="dataset", revision=rev, allow_patterns=[f"{p}/**" for p in names], local_dir=target
    )
    for p in names:
        toml = target / p / "task.toml"
        text = toml.read_text(encoding="utf-8")
        text = text.replace('"${OPENAI_API_KEY}"', '"${OPENAI_API_KEY:-}"')
        text = text.replace('HF_TOKEN = "${HF_TOKEN}"', 'HF_TOKEN = ""')
        text = re.sub(r'^memory\s*=\s*"[^"]*"\s*\n?', "", text, flags=re.M)
        if re.search(r"^memory_mb\s*=", text, flags=re.M):
            text = re.sub(
                r"^memory_mb\s*=\s*(\d+).*$",
                lambda m: f"memory_mb = {max(int(m.group(1)), memory_mb)}",
                text,
                flags=re.M,
            )
        else:
            text = re.sub(r"^\[environment\]$", f"[environment]\nmemory_mb = {memory_mb}", text, count=1, flags=re.M)
        text = re.sub(r"^allow_internet\s*=\s*false$", "allow_internet = true", text, flags=re.M)
        text = re.sub(r'^network_mode\s*=\s*"(no-network|allowlist)"$', 'network_mode = "public"', text, flags=re.M)
        text = re.sub(r"^(allowed_hosts|network_allow)\s*=.*\n?", "", text, flags=re.M)
        toml.write_text(text, encoding="utf-8")
    partial = archive.with_name(f"{archive.name}.{os.getpid()}.partial")
    with tarfile.open(partial, "w:gz") as tar:
        tar.add(target, arcname=".")
    os.replace(partial, archive)
    return str(target)


def resolve_served_model(checkpoint: str, base_serve_dir: pathlib.Path, work_dir: pathlib.Path) -> pathlib.Path:
    """Return a vLLM-servable directory for `base`, a LoRA adapter checkpoint, or the reference LoRA."""
    if checkpoint == "base":
        return base_serve_dir
    if checkpoint == "adapter":
        from huggingface_hub import snapshot_download

        checkpoint = snapshot_download(
            "harness-hub/Nanbeige4.3-3B-pi-adapted",
            revision="ee3d3cc9659ed26e708e96b30b5b5d0e4a314722",
            allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
        )
    ckpt_path = pathlib.Path(checkpoint)
    if (ckpt_path / "adapter_config.json").is_file():
        merged = work_dir / f"merged-{ckpt_path.name}"
        if (merged / ".merged_ok").is_file():
            return merged
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        print(f"[eval] merging LoRA adapter {ckpt_path} into {base_serve_dir} on CPU...", flush=True)
        t0 = time.monotonic()
        base = AutoModelForCausalLM.from_pretrained(
            str(base_serve_dir), dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
        )
        merged_model = PeftModel.from_pretrained(base, str(ckpt_path)).merge_and_unload()
        merged.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(merged))
        for fn in (
            "configuration_nanbeige.py",
            "modeling_nanbeige.py",
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "generation_config.json",
        ):
            src = base_serve_dir / fn
            if src.is_file():
                shutil.copy2(src, merged / fn)
        (merged / ".merged_ok").write_text("ok\n", encoding="utf-8")
        print(f"[eval] merged adapter in {time.monotonic() - t0:.1f}s -> {merged}", flush=True)
        return merged

    raise FileNotFoundError(f"No LoRA adapter at {ckpt_path}")


def _isolate_infra_failures(out_dir: pathlib.Path) -> tuple[float, int]:
    """Move `no_turns` or <=2-turn error pairs aside for retry; return `(coverage, n_moved)`."""
    summary = out_dir / "summary.json"
    pairs_dir = out_dir / "pairs"
    if not pairs_dir.is_dir():
        return 0.0, 0
    retried = {p.name for p in out_dir.glob("pairs-infra-*/*.json")}
    bad: list[pathlib.Path] = []
    for p in pairs_dir.glob("*.json"):
        if p.name in retried:
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        err = str(r.get("error") or "")
        if "no_turns" in err or (err and r.get("model_calls") in (0, 1, 2)):
            bad.append(p)
    if bad:
        aside = out_dir / f"pairs-infra-{int(time.time())}"
        aside.mkdir(parents=True, exist_ok=True)
        for p in bad:
            p.rename(aside / p.name)
        if summary.exists():
            summary.rename(aside / "summary.json")
    cov = float(json.loads(summary.read_text(encoding="utf-8"))["overall"]["coverage"]) if summary.exists() else 0.0
    return cov, len(bad)


def _summarize(records: list[dict[str, Any]], expected: int) -> dict[str, Any]:
    graded = [r for r in records if r.get("reward") is not None]
    solved = [r for r in graded if float(r["reward"]) >= 1.0]

    def _mean(key: str, rows: list[dict[str, Any]]) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "pairs": expected,
        "graded": len(graded),
        "coverage": round(len(graded) / max(1, expected), 4),
        "pass_at_1": round(len(solved) / len(graded), 4) if graded else None,
        "solved": len(solved),
        "mean_reward": _mean("reward", graded),
        "mean_tool_calls": _mean("tool_calls", graded),
        "mean_tool_calls_solved": _mean("tool_calls", solved),
        "mean_model_calls": _mean("model_calls", graded),
        "mean_generated_tokens": _mean("generated_tokens", graded),
        "mean_generated_tokens_solved": _mean("generated_tokens", solved),
    }


def run_benchmark_eval(
    *,
    server_urls: list[str],
    vllm_urls: list[str],
    served_model: str,
    checkpoint_label: str,
    split_dir: str,
    harness: str,
    sandbox: str,
    n_tasks: int,
    concurrency: int,
    temperature: float,
    top_p: float,
    agent_step_limit: int,
    agent_timeout: float,
    out_dir: pathlib.Path,
) -> dict[str, Any]:
    from evaluate_harbor import run_pair
    from harbor_env.harness import HarborSessionFactory
    from openenv.core.harness.capture.upstream import training_sampling

    if len(server_urls) != len(vllm_urls) or not server_urls:
        raise ValueError(
            f"server_urls ({len(server_urls)}) and vllm_urls ({len(vllm_urls)}) must be non-empty and equal length"
        )

    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    if float(top_p) >= 1.0:
        sampling: dict[str, Any] = training_sampling(
            {"temperature": temperature, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}
        )
        purpose = "train"
    else:
        sampling = {"temperature": float(temperature), "top_p": float(top_p), "top_k": -1, "repetition_penalty": 1.0}
        purpose = "eval"

    # Each Harbor server uses one GPU for every turn of the same task.
    factories: list[Any] = []
    for srv_u, llm_u in zip(server_urls, vllm_urls, strict=True):
        fac = HarborSessionFactory(
            srv_u,
            split=split_dir,
            harness=harness,
            sandbox=sandbox,
            llm_url=llm_u,
            model=served_model,
            agent_timeout_sec=agent_timeout,
            agent_step_limit=agent_step_limit,
            reward_key="correctness,reward",
            purpose=purpose,
            num_tasks=n_tasks,
            sampling=sampling,
        )
        fac.tasks()
        factories.append(fac)

    rows = factories[0].prompt_rows()
    if len(rows) != n_tasks or len({row["task_name"] for row in rows}) != n_tasks:
        raise ValueError(f"Expected {n_tasks} distinct tasks in {split_dir}")

    def pair_path(row: dict[str, Any]) -> pathlib.Path:
        return pairs_dir / f"{row['task_name']}--{harness}.json"

    pending = [
        row
        for row in rows
        if not pair_path(row).exists() or json.loads(pair_path(row).read_text()).get("reward") is None
    ]
    print(
        f"[eval] {out_dir.name}: {len(rows)} tasks, {len(pending)} pending "
        f"(concurrency={concurrency}, sticky_gpus={len(factories)}, top_p={top_p})",
        flush=True,
    )

    def _run_one(row: dict[str, Any]) -> dict[str, Any]:
        slot = int(row["task_index"]) % len(factories)
        return {**run_pair(factories[slot], row), "gpu_slot": slot}

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = {pool.submit(_run_one, row): row for row in pending}
            for idx, fut in enumerate(as_completed(futs), 1):
                row = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"reward": None, "error": f"{type(exc).__name__}: {exc}"}
                rec = {"task_name": row["task_name"], "task_index": row["task_index"], "harness": harness, **res}
                pair_path(row).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                print(
                    f"  [{idx}/{len(pending)}] {row['task_name']} (gpu={res.get('gpu_slot')}) "
                    f"reward={res.get('reward')} calls={res.get('model_calls')} el={res.get('elapsed_s')}s",
                    flush=True,
                )
    finally:
        for fac in factories:
            if getattr(fac, "_env", None) is not None:
                try:
                    fac._env.close()
                except Exception:
                    pass

    records = [json.loads(pair_path(row).read_text(encoding="utf-8")) for row in rows if pair_path(row).exists()]
    summary = {
        "model": DEFAULT_MODEL_ID,
        "checkpoint": checkpoint_label,
        "harness": harness,
        "split": split_dir,
        "temperature": temperature,
        "top_p": top_p,
        "agent_step_limit": agent_step_limit,
        "agent_timeout": agent_timeout,
        "sticky_gpus": len(factories),
        "overall": _summarize(records, len(rows)),
        "harnesses": {harness: _summarize(records, len(rows))},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scripts", default="/outputs/nanbeige43/eval")
    p.add_argument("--data-root", default="/outputs")
    p.add_argument("--run-name", default="Nanbeige4.3-3B-pi")
    p.add_argument("--checkpoint", required=True, help="base, adapter (requires access), or a local checkpoint path")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    p.add_argument("--harness", default="pi")
    p.add_argument("--benches", default="tbfull", help="Comma-separated subset of: tbfull, sbp")
    p.add_argument("--tb21-split", default=TB21_DEFAULT_SPLIT)
    p.add_argument("--sbp-split", default=SBP_DEFAULT_SPLIT)
    p.add_argument("--tb21-timeout", type=float, default=7200.0)
    p.add_argument("--sbp-timeout", type=float, default=7200.0)
    p.add_argument("--agent-step-limit", type=int, default=100)
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--max-output-tokens", type=int, default=20480)
    p.add_argument(
        "--kv-cache-dtype",
        default="auto",
        help="vLLM KV cache dtype (`auto` BF16 recommended for looped Nanbeige; `fp8` degrades into early loops)",
    )
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument(
        "--repeats", type=int, default=1, help="Number of independent passes per benchmark (1 or 3 for avg@3)"
    )
    p.add_argument("--n-tasks", type=int, default=0, help="Override task count (smoke test only); 0 = full benchmark")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--expose", choices=("cloudflare", "gradio"), default="cloudflare")
    p.add_argument("--tag-suffix", default="")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    benches = [b.strip() for b in args.benches.split(",") if b.strip()]
    thinking = not args.no_thinking
    ckpt_label = "base" if args.checkpoint == "base" else pathlib.Path(args.checkpoint).name

    if args.dry_run:
        print(
            json.dumps(
                {
                    "checkpoint": args.checkpoint,
                    "checkpoint_label": ckpt_label,
                    "benches": benches,
                    "tb21_split": args.tb21_split,
                    "sbp_split": args.sbp_split,
                    "harness": args.harness,
                    "thinking": thinking,
                    "preserve_thinking": thinking,
                    "max_model_len": args.max_model_len,
                    "max_output_tokens": args.max_output_tokens,
                    "kv_cache_dtype": args.kv_cache_dtype,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "repeats": args.repeats,
                },
                indent=2,
            )
        )
        return

    signal.signal(signal.SIGTERM, lambda s, _f: (_cleanup(), sys.exit(128 + s)))
    signal.signal(signal.SIGINT, lambda s, _f: (_cleanup(), sys.exit(128 + s)))

    data_root = pathlib.Path(args.data_root)
    scripts_dir = pathlib.Path(args.scripts)
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from launcher_train_nanbeige import apply_runtime_patches, ensure_cloudflared, probe_vllm_nanbeige, wait_for_vllm

    if args.expose == "cloudflare":
        ensure_cloudflared(data_root)
    apply_runtime_patches(
        harness=args.harness,
        max_model_len=args.max_model_len,
        max_output_tokens=args.max_output_tokens,
        thinking=thinking,
        disable_pi_compaction=False,
    )

    # 1. Prepare base model + merge checkpoint if LoRA
    base_serve_dir = pathlib.Path("/tmp/Nanbeige4.3-3B")
    if not (base_serve_dir / ".nanbeige43_prepared").is_file():
        subprocess.run(
            [
                sys.executable,
                str(scripts_dir / "prepare_model.py"),
                "--model",
                args.model,
                "--revision",
                args.model_revision,
                "--out",
                str(base_serve_dir),
            ],
            check=True,
        )
    served_dir = resolve_served_model(args.checkpoint, base_serve_dir, pathlib.Path("/tmp/eval-work"))

    # 2. Clone OpenEnv envs/ for harbor_env.harness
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
    sys.path.insert(0, str(openenv_src / "envs"))

    # 3. Start one vLLM worker per GPU.
    gpu_ids = [
        ln.strip()
        for ln in subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.splitlines()
        if ln.strip()
    ]
    if not gpu_ids:
        raise RuntimeError("No visible GPU")
    n_gpus = len(gpu_ids)
    chat_kwargs = {"enable_thinking": True, "preserve_thinking": True} if thinking else {"enable_thinking": False}
    eval_root = data_root / "eval" / args.run_name
    eval_root.mkdir(parents=True, exist_ok=True)

    vllm_specs: list[tuple[str, subprocess.Popen, pathlib.Path]] = []
    max_num_seqs = max(16, (2 * args.concurrency + n_gpus - 1) // n_gpus)
    for idx, gid in enumerate(gpu_ids):
        vport = 8000 + idx
        vurl = f"http://127.0.0.1:{vport}"
        vlog = eval_root / f"vllm-{ckpt_label}-gpu{gid}.log"
        vllm_cmd = [
            _venv_bin("vllm"),
            "serve",
            str(served_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(vport),
            "--dtype",
            "bfloat16",
            "--trust-remote-code",
            "--tensor-parallel-size",
            "1",
            "--data-parallel-size",
            "1",
            "--max-model-len",
            str(args.max_model_len),
            "--max-num-seqs",
            str(max_num_seqs),
            "--gpu-memory-utilization",
            "0.88",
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
        ]
        if args.kv_cache_dtype and args.kv_cache_dtype != "auto":
            vllm_cmd += ["--kv-cache-dtype", args.kv_cache_dtype]
        venv = {
            "CUDA_VISIBLE_DEVICES": gid,
            "OPENBLAS_NUM_THREADS": "4",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
        }
        vproc = _spawn(vllm_cmd, vlog, env=venv)
        vllm_specs.append((vurl, vproc, vlog))

    vllm_urls: list[str] = []
    for vurl, vproc, vlog in vllm_specs:
        wait_for_vllm(vurl, vproc, vlog)
        probe_vllm_nanbeige(vurl, str(served_dir), thinking=thinking)
        vllm_urls.append(vurl)
    print(
        f"[eval] all {n_gpus} independent sticky vLLM GPUs ready (kv={args.kv_cache_dtype}, max_out={args.max_output_tokens})",
        flush=True,
    )

    # 4. Run each requested benchmark (+ repeats) with infra-retry loop
    bench_defs = {
        "tbfull": {
            "tag": "tb21-full",
            "split": args.tb21_split,
            "n_tasks": args.n_tasks or 89,
            "memory_mb": 8192,
            "timeout": args.tb21_timeout,
        },
        "sbp": {
            "tag": "sbp-hard51",
            "split": args.sbp_split,
            "n_tasks": args.n_tasks or 51,
            "memory_mb": 4096,
            "timeout": args.sbp_timeout,
        },
    }

    all_clean = True
    mode_tag = "think" if thinking else "nothink"
    suffix = f"-{args.tag_suffix}" if args.tag_suffix else ""
    port_offset = 0

    for bkey in benches:
        spec = bench_defs[bkey]
        local_split = prepare_eval_split(
            spec["split"],
            n_tasks=spec["n_tasks"],
            memory_mb=spec["memory_mb"],
            data_root=data_root,
            target=pathlib.Path(f"/tmp/eval-split-{bkey}"),
        )
        for rep in range(1, args.repeats + 1):
            rep_sfx = f"-r{rep}" if args.repeats > 1 else ""
            out_dir = eval_root / f"{ckpt_label}_{spec['tag']}-{args.harness}-{mode_tag}{suffix}{rep_sfx}"
            out_dir.mkdir(parents=True, exist_ok=True)
            cov, _ = _isolate_infra_failures(out_dir)
            if cov >= MIN_COVERAGE:
                print(f"[eval] {out_dir.name} already clean (coverage={cov:.3f}); skipping", flush=True)
                continue

            for attempt in range(1, args.max_attempts + 1):
                srv_procs: list[subprocess.Popen] = []
                srv_urls: list[str] = []
                trials_root = pathlib.Path(f"/tmp/eval-trials/{out_dir.name}-a{attempt}")
                per_srv_envs = max(8, (args.concurrency + n_gpus - 1) // n_gpus + 4)
                try:
                    for g_idx in range(n_gpus):
                        sp = 8200 + 10 * port_offset
                        cp = 8300 + 10 * port_offset
                        port_offset += 1
                        tdir = trials_root / f"gpu{g_idx}"
                        srv_proc, _ = _start_harbor_server(
                            local_split,
                            sp,
                            cp,
                            args.expose,
                            args.max_model_len,
                            args.max_output_tokens,
                            per_srv_envs,
                            tdir,
                            out_dir / f"openenv-server-a{attempt}-g{g_idx}.log",
                        )
                        srv_procs.append(srv_proc)
                        srv_urls.append(f"http://127.0.0.1:{sp}")
                        if g_idx + 1 < n_gpus:
                            time.sleep(3)

                    summary = run_benchmark_eval(
                        server_urls=srv_urls,
                        vllm_urls=vllm_urls,
                        served_model=str(served_dir),
                        checkpoint_label=ckpt_label,
                        split_dir=local_split,
                        harness=args.harness,
                        sandbox="hf-sandbox",
                        n_tasks=spec["n_tasks"],
                        concurrency=args.concurrency,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        agent_step_limit=args.agent_step_limit,
                        agent_timeout=spec["timeout"],
                        out_dir=out_dir,
                    )
                finally:
                    for sp_proc in srv_procs:
                        _stop_process(sp_proc)
                        if sp_proc in _children:
                            _children.remove(sp_proc)
                    if trials_root.exists():
                        with tarfile.open(out_dir / f"trials-a{attempt}.tar.gz", "w:gz") as tar:
                            tar.add(trials_root, arcname="trials")
                        shutil.rmtree(trials_root, ignore_errors=True)

                cov, n_bad = _isolate_infra_failures(out_dir)
                ov = summary["overall"]
                print(
                    f"[eval] {out_dir.name} attempt {attempt}: pass@1={ov['pass_at_1']} "
                    f"({ov['solved']}/{ov['graded']}) coverage={cov:.3f} no_turns_moved={n_bad}",
                    flush=True,
                )
                if cov >= MIN_COVERAGE and n_bad == 0:
                    break
                if attempt < args.max_attempts:
                    time.sleep(30)
            else:
                all_clean = False
                print(
                    f"[eval] WARNING {out_dir.name} still below {MIN_COVERAGE} coverage after {args.max_attempts} attempts",
                    flush=True,
                )

    if not all_clean:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    finally:
        _cleanup()
        sys.stdout.flush()
