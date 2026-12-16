# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""One round of the Inkling 2 Mini checkpoint listener on HF Jobs: evaluate the newest training checkpoint not yet evaluated.

Scheduled by eval_listener_hf.sh (hourly, one instance at a time). Reads the training runs that the cluster's
sync_live.sh mirrors to the bucket (/outputs/runs/<run>/checkpoint-N, adapter only). Each round:

1. The base model first, under each run's harness, while one of its evals is incomplete: the reference on the same hardware.
2. Else the newest step (a multiple of --every) with a checkpoint not yet evaluated on every --bench, one checkpoint:
   each policy is served alone, as the cluster evals are. Newest first, so a listener that falls behind skips steps.
   Its missing benchmarks run at once on the one vLLM (launcher_eval.py --also-eval): the server starts once a round.
3. The adapter is staged for vLLM next to the checkpoint (checkpoint-N/vllm): the trainer saves transformers' module
   names, vLLM loads Inkling 2 Loop's LoRA by the checkpoint's own (the trainer renames them the same way when it syncs).
4. launcher_eval.py --eval-lora (the quantized base and the adapter on one vLLM nightly, as in training), relaunched up
   to --max-attempts times until the eval is clean: MIN_COVERAGE of its tasks graded and no `no_turns` pair (graded 0 although the agent
   never reached the model; set aside in pairs-infra-<time>/ and run again).

Results: /outputs/eval/<label>_<tag>/, tag `<bench>-<harness>-effort-<effort>-hfjobs`: never mixed with the cluster's
B300 evals, which the cluster also copies to the bucket's eval/.
"""

import argparse
import glob
import json
import pathlib
import re
import struct
import subprocess
import sys
import time


DATA = pathlib.Path("/outputs")
# An eval counts as done once this share of its tasks is graded: two Terminal-Bench 2.1 tasks fail their image's
# `apt-get install` on every attempt (87 of 89 is 0.977), and requiring every task kept the listener on the base model
MIN_COVERAGE = 0.97
MODEL = "thinkingmachines/Inkling-2-Mini"
# As async_grpo_harbor.py's INKLING2_VLLM_NAMES: vLLM loads Inkling 2 adapters by the checkpoint's module names
VLLM_NAMES = [
    (".language_model.layers.", ".llm.layers."),
    (".self_attn.q_proj.linear.", ".attn.wq_du."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."),
    (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."),
    (".self_attn.o_proj.gate_proj.", ".attn.gate_attn."),
    (".self_attn.relative_position_bias.linear.", ".attn.wr_du."),
    (".self_attn.sink_proj.", ".attn.attn_sink_proj."),
]
# As Inkling-2-Mini/eval_slurm.sh
BENCHES = {
    "tbfull": ("tb21-full", {"split": "harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb",
                             "n_tasks": 1000, "sandbox_memory_mb": 8192, "agent_step_limit": 100, "agent_timeout": 3600}),
    "sbp": ("sbp-hard51", {"split": "harness-hub/swebench-pro-v2-hard51-harbor", "n_tasks": 51,
                           "sandbox_memory_mb": 4096, "agent_step_limit": 100, "agent_timeout": 7200}),
    # As Scale's SWE-Bench Pro V2 leaderboard: the agent stopped at 2940 s of its 3000 s budget, 250 turns
    "sbpscale": ("sbp-hard51-scale", {"split": "harness-hub/swebench-pro-v2-hard51-harbor", "n_tasks": 51,
                                      "sandbox_memory_mb": 4096, "agent_step_limit": 250, "agent_timeout": 2940}),
    # Terminal-Bench 4.1 with prebuilt images (scripts/build_tb41_images.sh, make_tb41_dataset.py): no multi-container
    # or GPU task. Capped at 2 h of the tasks' 8 h, so not comparable with leaderboards run to the tasks' own limits
    "tb41": ("tb41", {"split": "harness-hub/terminal-bench-4.1-harbor", "n_tasks": 1000, "sandbox_memory_mb": 16384,
                      "agent_step_limit": 250, "agent_timeout": 7200}),
    # avg@3: three independent evals of the same tasks (tags -r1, -r2, -r3), averaged, where one attempt is too noisy.
    # 2 h for TB 2.1's hard tasks: at 1 h, 14-18 of the 30 ran out of time, so the score mostly measured time-outs
    "tbhard3": ("tb21-hard", {"split": "harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb",
                              "difficulty": "hard:1000", "n_tasks": 1000, "sandbox_memory_mb": 8192,
                              "agent_step_limit": 250, "agent_timeout": 7200, "repeats": 3}),
    "tbfull3": ("tb21-full", {"split": "harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb",
                              "n_tasks": 1000, "sandbox_memory_mb": 8192, "agent_step_limit": 100, "agent_timeout": 3600,
                              "repeats": 3}),
    # TB 2.1 avg@3 with a 3 h agent timeout instead of 1 h: at effort high, 40-47% of 1 h attempts ran out of time, so
    # the score followed the eval server's seconds per call. At 3 h the 100-step limit binds first (100 calls at ~60 s),
    # and the score no longer depends on server load
    "tbfull3x": ("tb21-full-3h", {"split": "harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb",
                                  "n_tasks": 1000, "sandbox_memory_mb": 8192, "agent_step_limit": 100,
                                  "agent_timeout": 10800, "repeats": 3}),
    "tb413": ("tb41", {"split": "harness-hub/terminal-bench-4.1-harbor", "n_tasks": 1000, "sandbox_memory_mb": 16384,
                       "agent_step_limit": 250, "agent_timeout": 7200, "repeats": 3}),
    # Terminal-Bench 2.1's 30 hard tasks, with the turn limit of sbpscale
    "tbhard": ("tb21-hard", {"split": "harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb",
                             "difficulty": "hard:1000", "n_tasks": 1000, "sandbox_memory_mb": 8192, "agent_step_limit": 250,
                             "agent_timeout": 3600}),
}  # fmt: skip


def label(policy):
    """launcher_eval.py's folder name for a policy, without the tag."""
    path = pathlib.Path(policy)
    name = str(path.relative_to(DATA)) if policy.startswith(str(DATA)) else policy
    return re.sub(r"[^\w.-]+", "_", name)


def clean(policy, tag):
    """Every task graded and none the model never saw; those are set aside (with the summary) to run again."""
    out = DATA / "eval" / f"{label(policy)}_{tag}"
    summary = out / "summary.json"
    pairs = {p: json.loads(p.read_text()) for p in (out / "pairs").glob("*.json")}
    # A pair already set aside once that fails the same way again is the task's own failure, not the engine's
    # (pytorch-model-cli ends every attempt with a JSON error after 2 model calls): it stays and counts
    retried = {p.name for p in out.glob("pairs-infra-*/*.json")}
    # As the eval_slurm.sh check: no turns at all, or an error within 2 model calls (a hung engine)
    no_turns = [p for p, r in pairs.items() if p.name not in retried and ("no_turns" in str(r.get("error") or "")
                or (r.get("error") and r.get("model_calls") in (0, 1, 2)))]
    if no_turns:
        aside = out / f"pairs-infra-{int(time.time())}"
        aside.mkdir()
        for pair in no_turns:
            pair.rename(aside / pair.name)
        if summary.exists():
            summary.rename(aside / "summary.json")
    coverage = json.loads(summary.read_text())["overall"]["coverage"] if summary.exists() else 0
    print(f"[check] {out.name}: coverage {coverage:.2f}, {len(no_turns)} no_turns pairs set aside", flush=True)
    return coverage >= MIN_COVERAGE and not no_turns


def done(policy, tag):
    """Evaluated under `tag` with at least MIN_COVERAGE of its tasks graded, without touching the folder."""
    summary = DATA / "eval" / f"{label(policy)}_{tag}" / "summary.json"
    return summary.exists() and json.loads(summary.read_text())["overall"]["coverage"] >= MIN_COVERAGE


def stage(checkpoint):
    """checkpoint-N/vllm: the adapter under the names vLLM loads, written by renaming the safetensors header only."""
    staged = checkpoint / "vllm"
    if (staged / "adapter_model.safetensors").exists():
        return staged
    raw = (checkpoint / "adapter_model.safetensors").read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    renamed = {}
    for name, entry in header.items():
        for old, new in VLLM_NAMES:
            name = name.replace(old, new)
        renamed[name] = entry
    config = json.loads((checkpoint / "adapter_config.json").read_text())
    # vLLM checks `target_modules` against its own module names too
    config["target_modules"] = sorted({n.split(".lora_")[0].rsplit(".", 1)[-1] for n in renamed if n != "__metadata__"})
    new_header = json.dumps(renamed).encode()
    new_header += b" " * (-len(new_header) % 8)  # safetensors pads the header to 8 bytes
    # File by file, the weights last and renamed into place: the bucket mount renames files, not necessarily directories
    staged.mkdir(exist_ok=True)
    (staged / "adapter_config.json").write_text(json.dumps(config, indent=2))
    tmp = staged / ".adapter_model.safetensors.tmp"
    tmp.write_bytes(struct.pack("<Q", len(new_header)) + new_header + raw[8 + size :])
    tmp.rename(staged / "adapter_model.safetensors")
    return staged


def tags(args, harness):
    """{bench, or `bench#k` for a repeated one: eval tag} for every --bench."""
    out = {}
    for b in args.bench:
        # A temperature other than 0.8, the earlier evals', gets its own folders: never mixed with them
        temp = "" if args.temperature == 0.8 else f"-temp{args.temperature:g}"
        tag = f"{BENCHES[b][0]}-{harness}-effort-{args.effort}{temp}-hfjobs" + (f"-{args.tag_suffix}" if args.tag_suffix else "")
        repeats = BENCHES[b][1].get("repeats", 0)
        out |= {f"{b}#{k}": f"{tag}-r{k}" for k in range(1, repeats + 1)} if repeats else {b: tag}
    return out


def next_policy(args):
    """(policy, harness, {bench: tag} still to do): each harness's base while an eval is incomplete, else the newest
    pending checkpoint of one run, the runs taking turns."""
    missing = lambda policy, harness: {b: t for b, t in tags(args, harness).items() if not done(policy, t)}
    harnesses = sorted({run.split("@")[1] for run in args.runs})
    for harness in [] if args.no_base else harnesses:
        if todo := missing(MODEL, harness):
            return MODEL, harness, todo
    # The runs take turns, starting from one that changes every hour (rounds start on the hour): taking the newest step
    # over all runs gave every round to the run furthest ahead
    turn = int(time.time() // 3600) % len(args.runs)
    for run in args.runs[turn:] + args.runs[:turn]:
        part, harness = run.split("@")
        pending = []
        for checkpoint in glob.glob(str(DATA / "runs" / f"*-{part}-*" / "checkpoint-*")):
            checkpoint = pathlib.Path(checkpoint)
            step = int(checkpoint.name.rsplit("-", 1)[1])
            weights = checkpoint / "adapter_model.safetensors"
            # sync_live.sh sends the weights last: a checkpoint counts once they have been there two minutes
            if step % args.every or not weights.exists() or time.time() - weights.stat().st_mtime < 120:
                continue
            if missing(str(checkpoint / "vllm"), harness):
                pending.append((step, checkpoint))
        if pending:
            step, checkpoint = max(pending, key=lambda p: p[0])
            return str(stage(checkpoint)), harness, missing(str(checkpoint / "vllm"), harness)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", nargs="+", choices=BENCHES, default=list(BENCHES), help="evaluated together, on one vLLM")
    p.add_argument("--runs", nargs="+", required=True, help="`<run folder glob part>@<harness>`, e.g. pi-run@pi")
    p.add_argument("--temperature", type=float, default=0.8, help="sampling temperature, e.g. 1.0 as in training")
    p.add_argument("--effort", default="none", help="reasoning effort: none (thinking off) or default (the template's)")
    p.add_argument("--every", type=int, default=10)
    # Several listeners on one base: only one evaluates it (or a one-off --checkpoint base job), the others skip it
    p.add_argument("--no-base", action="store_true", help="leave the base model to another job")
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--vllm-commit", required=True)
    # One eval of a given policy instead of the newest pending one: `base`, or a step of the single --runs entry. For
    # one-off jobs run side by side, each on its own policy
    p.add_argument("--checkpoint", help="`base` or a step, e.g. 60")
    # A smoke run (with --checkpoint): the first N tasks only, in a folder of their own (`...-hfjobs-<suffix>`)
    p.add_argument("--n-tasks", type=int, help="the benchmark's first N tasks instead of all")
    p.add_argument("--tag-suffix", default="", help="appended to the eval tag, e.g. smoke")
    # Sessions per evaluated tag, instead of the default share of 32 per benchmark (10 for one repeated benchmark)
    p.add_argument("--inflight", type=int, help="concurrent rollouts per eval tag, e.g. 32")
    args = p.parse_args()

    if args.checkpoint:
        part, harness = args.runs[0].split("@")
        if args.checkpoint == "base":
            found = (MODEL, harness, tags(args, harness))
        else:
            (checkpoint,) = glob.glob(str(DATA / "runs" / f"*-{part}-*" / f"checkpoint-{args.checkpoint}"))
            found = (str(stage(pathlib.Path(checkpoint))), harness, tags(args, harness))
    else:
        found = next_policy(args)
    if found is None:
        print("nothing new to evaluate", flush=True)
        return
    policy, harness, todo = found
    # 64 sequences per benchmark evaluated at once
    # 32 sessions per benchmark, shared by its repeats
    inflight = args.inflight or max(8, 32 * len({key.split("#")[0] for key in todo}) // len(todo))
    extra = f"--max-num-seqs {2 * inflight * len(todo)} --enable-prefix-caching"
    if args.effort != "default":
        extra += f" --default-chat-template-kwargs '{{\"reasoning_effort\": \"{args.effort}\"}}'"
    cmd = [
        "uv", "run", str(DATA / "launcher_eval.py"),
        "--data-root", str(DATA), "--model", MODEL, "--eval-lora", "--eval-checkpoints", f"{policy}@{harness}",
        # cloudflare, as training: gradio's share server failed on 2026-11-28 (expired certificate, then refused logins)
        "--sandbox", "hf-sandbox", "--expose", "cloudflare", "--max-inflight", str(inflight), "--max-model-len", "131072",
        "--vllm-device", "0", "--vllm-commit", args.vllm_commit,
        "--eval-temperature", str(args.temperature),
        # --thinking leaves Qwen's enable_thinking switch alone; Inkling's thinking is the effort
        "--tool-call-parser", "inkling", "--reasoning-parser", "inkling", "--thinking", "--max-output-tokens", "32768",
        f"--vllm-extra-args={extra}",
    ]  # fmt: skip
    if harness == "deepseek-harness":
        # The effort it sends on every call (OpenEnv's agent class): dsh takes a level, not the template's default
        if args.effort == "default":
            sys.exit("deepseek-harness needs an explicit --effort (e.g. max, as the harness-leaderboard runs Inkling 2 Mini)")
        cmd += ["--deepseek-harness-effort", args.effort]
    for attempt in range(1, args.max_attempts + 1):
        # The first benchmark as the launcher's own, the others on the same vLLM (--also-eval)
        # Every key set: an --also-eval spec inherits the rest from the first benchmark, whose difficulty filter (tb21-hard's
        # `hard`) left Terminal-Bench 4.1, whose tasks declare none, with no task at all
        specs = [{"difficulty": "", **BENCHES[key.split("#")[0]][1], "eval_tag": t} for key, t in todo.items()]
        specs = [{k: v for k, v in spec.items() if k != "repeats"} for spec in specs]
        if args.n_tasks:
            specs = [{**spec, "n_tasks": args.n_tasks} for spec in specs]
        first = specs[0]
        bench_args = ["--eval-tag", first["eval_tag"], "--split", first["split"], "--n-tasks", str(first["n_tasks"]),
                      "--sandbox-memory-mb", str(first["sandbox_memory_mb"]), "--agent-step-limit", str(first["agent_step_limit"]),
                      "--agent-timeout", str(first["agent_timeout"])]  # fmt: skip
        bench_args += ["--difficulty", first["difficulty"]] if "difficulty" in first else []
        bench_args += [a for spec in specs[1:] for a in ("--also-eval", json.dumps(spec))]
        print(f"{time.strftime('%T')} attempt {attempt}: {policy}@{harness} -> {', '.join(todo.values())}", flush=True)
        rc = subprocess.run(cmd + bench_args).returncode
        if rc:
            print(f"{time.strftime('%T')} launcher exited {rc}", flush=True)
        # Only the benchmarks that are not clean yet run again
        todo = {b: t for b, t in todo.items() if not clean(policy, t)}
        if not todo:
            return
        time.sleep(60)
    sys.exit(f"{policy} still not clean after {args.max_attempts} attempts: {', '.join(todo.values())}")


if __name__ == "__main__":
    main()
