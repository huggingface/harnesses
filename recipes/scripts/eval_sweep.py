# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""One scheduled eval job for the three final runs: evaluate every checkpoint not evaluated yet, then exit.

Each run of this job looks at /outputs/runs for the checkpoints the training jobs saved, keeps the milestones (every
`stride` steps, which is every saved checkpoint at 10, and the last step), skips those with a complete summary, and evaluates the rest with
/outputs/launcher_eval.py, one model at a time, all its new adapters on one vLLM. With nothing new, it exits in seconds.

    hf jobs scheduled uv run "0 */6 * * *" eval_sweep.py --no-concurrency --flavor h200 ... -- LFM2.5-24B-A2B
    hf jobs uv run --flavor h200 ... eval_sweep.py -- TwIL-8B traj2envs-heldout
"""

import json
import pathlib
import re
import subprocess
import sys


ROOT = pathlib.Path("/outputs")
HARNESSES = ("pi", "hermes", "opencode")
BATCH = 6  # checkpoints per launcher call
# How sandboxes reach each capture proxy. Cloudflare quick tunnels kept failing to start with several jobs asking at once
EXPOSE = "gradio"
TRAJ2ENVS = "harness-hub/traj2envs-rl@191a751bda511eada76f6a9a76513d143321a64a"
LFM3_VLLM = "https://raw.githubusercontent.com/atmikshetty/vllm/5f67fbcbb2336b0e551c0df2b4c0eb51b030c553"

MODELS = [
    {
        "model": "LiquidAI/LFM2.5-24B-A2B",
        "job": "6aedb47a0e0338d1bb8107e8",
        "stride": 10,
        "last": 200,
        "released": {"pi": 170, "hermes": 50, "opencode": 160},
        "flags": ["--tool-call-parser", "lfm2", "--reasoning-parser", "qwen3", "--max-inflight", "32"],
    },
    {
        "model": "LiquidAI/LFM3-1.7B",
        "job": "6aedb4820e0338d1bb8107eb",
        "stride": 10,
        "last": 400,
        "released": {"pi": 400, "hermes": 400, "opencode": 400},
        "flags": [
            "--vllm-commit", "fac2ce2eb3633c44a104a66dbb30d0e6c7f4493e",
            "--vllm-overlay", f"{LFM3_VLLM}/vllm/model_executor/models/lfm3.py",
            "--vllm-overlay", f"{LFM3_VLLM}/vllm/model_executor/models/registry.py",
            "--vllm-overlay", f"{LFM3_VLLM}/vllm/model_executor/layers/mamba/ops/causal_conv1d.py",
            "--vllm-extra-args=--trust-remote-code",
            "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3", "--max-inflight", "32",
        ],
    },
    {
        "model": "webAI-Official/TwIL-8B",
        "job": "6aedb49dc78863f9c63408be",
        "stride": 10,
        "last": 100,
        "released": {"pi": 90, "hermes": 60, "opencode": 100},
        "flags": [
            "--vllm-extra-args=--chat-template /outputs/twil_chat_template.jinja",
            "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
            "--max-output-tokens", "32768", "--max-inflight", "24", "--agent-step-limit", "30", "--agent-timeout", "1200",
        ],
    },
]  # fmt: skip

# SmolDataEnvs: every milestone, against the bases' existing `final-heldout` evals. traj2envs: the base and the checkpoint
# released for each harness (`released`, as in release_adapters.py).
SPLITS = [
    {
        "tag": "final-heldout",
        "harnesses": HARNESSES,
        "base": False,
        "only_released": False,
        "flags": [
            "--split", "FineEnvs/SmolDataEnvs-harbor-train", "--task-offset", "1000", "--difficulty", "easy,medium",
            "--n-tasks", "150", "--docker-image", "docker.io/ybelkada/env-data-agent-train:opencode-1.19.5",
        ],
    },
    {
        "tag": "traj2envs-heldout",
        "harnesses": HARNESSES,
        "base": True,
        "only_released": True,
        "flags": ["--split", TRAJ2ENVS, "--task-offset", "230", "--n-tasks", "40"],
    },
]  # fmt: skip


def done(label: str, harnesses: str) -> bool:
    """Whether eval/<label> holds a complete summary for these harnesses, as launcher_eval.py checks it."""
    summary = ROOT / "eval" / label / "summary.json"
    if not summary.exists():
        return False
    result = json.loads(summary.read_text())
    return sorted(result["harnesses"]) == sorted(harnesses.split(",")) and result["overall"]["coverage"] >= 1


def pending(spec: dict, split: dict) -> list[str]:
    """`<checkpoint>@<harness>` entries of this model's milestones not evaluated on this split yet."""
    entries = []
    if split["base"]:
        label = re.sub(r"[^\w.-]+", "_", spec["model"]) + f"_{split['tag']}"
        if not done(label, ",".join(split["harnesses"])):
            entries.append(f"{spec['model']}@{','.join(split['harnesses'])}")
    name = spec["model"].split("/")[-1]
    for run in sorted((ROOT / "runs").iterdir()):
        match = re.fullmatch(rf"{re.escape(name)}-({'|'.join(HARNESSES)})-{spec['job']}-[0-9a-f]+", run.name)
        if not match or match[1] not in split["harnesses"]:
            continue
        for checkpoint in sorted(run.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1])):
            step = int(checkpoint.name.rsplit("-", 1)[1])
            if split["only_released"]:
                milestone = step == spec["released"][match[1]]
            else:
                milestone = step % spec["stride"] == 0 or step == spec["last"]
            # trainer_state.json is written last, so its presence means the checkpoint is complete
            if not milestone or not (checkpoint / "trainer_state.json").exists():
                continue
            if not done(f"runs_{run.name}_{checkpoint.name}_{split['tag']}", match[1]):
                entries.append(f"{checkpoint}@{match[1]}")
    return entries


def main() -> None:
    # Optional arguments narrow the sweep to the models (e.g. `TwIL-8B`) and splits (e.g. `traj2envs-heldout`) they name,
    # so separate jobs can share the work
    args = [arg for arg in sys.argv[1:] if arg != "--"]
    tags = [arg for arg in args if arg in {split["tag"] for split in SPLITS}]
    names = [arg for arg in args if arg not in tags]
    rc = 0
    for spec in MODELS:
        if names and not any(name in spec["model"] for name in names):
            continue
        for split in SPLITS:
            if tags and split["tag"] not in tags:
                continue
            entries = pending(spec, split)
            print(f"[sweep] {spec['model']} {split['tag']}: {len(entries)} to evaluate", flush=True)
            # Each checkpoint gets its own server and Cloudflare quick tunnel; 30 at once exceed what Cloudflare hands
            # out and the whole launcher fails, so evaluate them in batches
            for i in range(0, len(entries), BATCH):
                cmd = [
                    "uv", "run", str(ROOT / "launcher_eval.py"),
                    "--data-root", str(ROOT), "--eval-lora", "--thinking", "--sandbox", "hf-sandbox",
                    "--model", spec["model"], "--max-model-len", "131072", "--eval-tag", split["tag"],
                    # The launcher patches a harness in only when it's listed here, whatever the entries ask for
                    "--eval-harnesses", ",".join(split["harnesses"]), "--expose", EXPOSE,
                    "--eval-checkpoints", *entries[i : i + BATCH], *spec["flags"], *split["flags"],
                ]  # fmt: skip
                rc = subprocess.run(cmd).returncode or rc
    sys.exit(rc)


if __name__ == "__main__":
    main()
