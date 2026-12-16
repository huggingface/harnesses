# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub", "torch", "transformers", "safetensors", "numpy", "sentencepiece", "protobuf", "pyyaml",
#     "tqdm", "requests",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Package the nine final adapters (three models × pi, hermes, opencode) and their GGUF versions as private repos.

Runs as an HF job with the training bucket mounted on /outputs. For each release it copies the chosen checkpoint,
writes a model card whose numbers come from the eval folders (paired against the base on the same tasks), converts the
adapter to GGUF with llama.cpp, and stages both repos under /outputs/release/<repo>/. With `--push`, it also creates the
private repos it can't find on the Hub and uploads them (repos already there are left as they are), then puts the
LFM3 and TwIL repos in private collections.

    hf jobs uv run --flavor cpu-upgrade --secrets HF_TOKEN --volume hf://buckets/<your user>/<bucket>:/outputs \
        release_adapters.py
    hf jobs uv run ... release_adapters.py -- --push
    hf jobs uv run ... release_adapters.py -- --cards
"""

import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request

from huggingface_hub import HfApi, snapshot_download


ROOT = pathlib.Path("/outputs")
ORG = "harness-hub"
TRAJ2ENVS = "harness-hub/traj2envs-rl"
SMOL = "FineEnvs/SmolDataEnvs-harbor-train"
LFM3_VLLM = "https://github.com/atmikshetty/vllm/tree/5f67fbcbb2336b0e551c0df2b4c0eb51b030c553"
SMOL_TASK = re.compile(r"\d{4}_\d+_\d+_qa_\d+")  # SmolDataEnvs task names; traj2envs ones are session IDs

MODELS = {
    "LiquidAI/LFM2.5-24B-A2B": {
        "job": "6aedb47a0e0338d1bb8107e8",
        "max_steps": 200,
        "smol_tasks": 300,
        "license": ("lfm1.0", "https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/main/LICENSE"),
        "vllm_flags": "--tool-call-parser lfm2 --reasoning-parser qwen3",
        "gguf_base": ("LiquidAI/LFM2.5-24B-A2B-GGUF", "LFM2.5-24B-A2B-Q8_0.gguf"),
        "rollouts": "up to 17 model calls and 600 s per rollout",
        "token_budget": "131,072",
        "hardware": "4× NVIDIA H200 on [HF Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs): vLLM on one, "
        "one trainer per harness on each of the other three",
    },
    "LiquidAI/LFM3-1.7B": {
        "job": "6aedb4820e0338d1bb8107eb",
        "max_steps": 400,
        "smol_tasks": 550,
        "license": ("lfm1.0", "https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE"),
        "vllm_flags": "--tool-call-parser qwen3_coder --reasoning-parser qwen3 --trust-remote-code",
        "gguf_base": ("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-Q8_0.gguf"),
        "rollouts": "up to 17 model calls and 600 s per rollout",
        "token_budget": "65,536",
        "hardware": "2× NVIDIA H200 on [HF Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs): vLLM on one, "
        "the three trainers (one per harness) sharing the other",
    },
    "webAI-Official/TwIL-8B": {
        "job": "6aedb49dc78863f9c63408be",
        "max_steps": 100,
        "smol_tasks": 400,
        "license": ("webai-non-commercial-license-ver.-1.0", "https://huggingface.co/webAI-Official/TwIL-8B/blob/main/LICENSE.md"),
        "vllm_flags": "--tool-call-parser qwen3_coder --reasoning-parser qwen3 --chat-template chat_template.jinja",
        "gguf_base": ("mradermacher/TwIL-8B-GGUF", "TwIL-8B.Q8_0.gguf"),
        "rollouts": "up to 30 model calls and 1,200 s per rollout",
        "token_budget": "65,536",
        "hardware": "4× NVIDIA H200 on [HF Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs): vLLM on one, "
        "one trainer per harness on each of the other three",
    },
}  # fmt: skip

# Private collections for the new models; the public LFM2.5 one is left as it is
COLLECTIONS = {
    "LiquidAI/LFM3-1.7B": "LFM3-1.7B Harness adapters",
    "webAI-Official/TwIL-8B": "TwIL-8B Harness adapters",
}

# (base model, harness, checkpoint step, repo name)
RELEASES = [
    ("LiquidAI/LFM2.5-24B-A2B", "pi", 170, "LFM2.5-24B-A2B-pi-v2"),
    ("LiquidAI/LFM2.5-24B-A2B", "hermes", 50, "LFM2.5-24B-A2B-hermes-v2"),
    ("LiquidAI/LFM2.5-24B-A2B", "opencode", 160, "LFM2.5-24B-A2B-opencode"),
    ("LiquidAI/LFM3-1.7B", "pi", 400, "LFM3-1.7B-pi"),
    ("LiquidAI/LFM3-1.7B", "hermes", 400, "LFM3-1.7B-hermes"),
    ("LiquidAI/LFM3-1.7B", "opencode", 400, "LFM3-1.7B-opencode"),
    ("webAI-Official/TwIL-8B", "pi", 90, "TwIL-8B-pi"),
    ("webAI-Official/TwIL-8B", "hermes", 60, "TwIL-8B-hermes"),
    ("webAI-Official/TwIL-8B", "opencode", 100, "TwIL-8B-opencode"),
]

HARNESSES = {
    "pi": {"name": "pi", "link": "https://github.com/earendil-works/pi", "agent": "the [pi](https://github.com/earendil-works/pi) coding agent"},
    "hermes": {"name": "Hermes", "link": "https://github.com/NousResearch/hermes-agent", "agent": "[Hermes Agent](https://github.com/NousResearch/hermes-agent)"},
    "opencode": {"name": "OpenCode", "link": "https://github.com/sst/opencode", "agent": "the [OpenCode](https://github.com/sst/opencode) coding agent"},
}  # fmt: skip

SPLITS = {
    "final-heldout": f"150 held-out tasks of [{SMOL}](https://huggingface.co/datasets/{SMOL}) (tasks 1,000 and up, "
    "easy and medium, none of them seen in training)",
    "traj2envs-heldout": f"40 held-out tasks of [{TRAJ2ENVS}](https://huggingface.co/datasets/{TRAJ2ENVS}) (tasks 230 "
    "and up, none of them seen in training)",
}


def label(path: str) -> str:
    return re.sub(r"[^\w.-]+", "_", path)


def pairs(folder: pathlib.Path, harness: str) -> dict[str, dict]:
    return {p.name.split("--")[0]: json.loads(p.read_text()) for p in (folder / "pairs").glob(f"*--{harness}.json")}


def paired(base: pathlib.Path, adapter: pathlib.Path, harness: str) -> dict | None:
    """pass@1 of both on the tasks both graded, the paired difference with its 95% interval, and the tool-call change on
    the tasks both solved."""
    b, a = pairs(base, harness), pairs(adapter, harness)
    tasks = [t for t in b if t in a and b[t].get("reward") is not None and a[t].get("reward") is not None]
    if not tasks:
        return None
    sb = [float(b[t]["reward"] >= 1.0) for t in tasks]
    sa = [float(a[t]["reward"] >= 1.0) for t in tasks]
    d = [x - y for x, y in zip(sa, sb)]
    n, mean = len(d), sum(d) / len(d)
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    both = [t for t in tasks if b[t]["reward"] >= 1.0 and a[t]["reward"] >= 1.0]
    calls_b = sum(b[t].get("tool_calls") or 0 for t in both)
    calls_a = sum(a[t].get("tool_calls") or 0 for t in both)
    return {
        "n": n,
        "base": sum(sb) / n,
        "adapter": sum(sa) / n,
        "delta": 100 * mean,
        "ci": 100 * 1.96 * sd / math.sqrt(n),
        "both": len(both),
        "calls": 100 * (calls_a / calls_b - 1) if calls_b else None,
    }


def tasks_seen(run: pathlib.Path, step: int, smol: int) -> tuple[int, int]:
    """Task groups trained up to `step`, split by source. Tasks run in folder-name order, every SmolDataEnvs task before
    every traj2envs one, so traj2envs is only reached after a full pass over SmolDataEnvs."""
    metrics = json.loads((run / "live.json").read_text())["metrics"]
    groups = round(sum(m.get("batch/groups_per_step", 0) for m in metrics if m["step"] <= step))
    return min(groups, smol), max(0, min(groups - smol, 230))


def pi_llama(served: str) -> str:
    return f"""```sh
pi install git:github.com/huggingface/pi-llama
pi --model llama-cpp/{served}
```"""


def use_section(harness: str, served: str, port: int) -> str:
    url = f"http://localhost:{port}/v1"
    if harness == "pi":
        return f"""Install pi (Node.js 22.19 or newer):

```sh
npm install -g --ignore-scripts @earendil-works/pi-coding-agent
```

Add the server to `~/.pi/agent/models.json`:

```json
{{
  "providers": {{
    "local": {{
      "baseUrl": "{url}",
      "api": "openai-completions",
      "apiKey": "dummy",
      "models": [{{ "id": "{served}" }}]
    }}
  }}
}}
```

`"api": "openai-completions"` matters: without it pi uses the Responses API, which this adapter was not trained or
evaluated with.

```sh
pi --provider local --model {served} --print "Which region had the highest revenue growth in sales.csv?"
```"""
    if harness == "hermes":
        return f"""Install Hermes:

```sh
curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash
```

Add the server to `~/.hermes/config.yaml`:

```yaml
model:
  default: {served}
  provider: custom
  base_url: {url}
  api_key: dummy
```

Hermes needs at least 64,000 tokens of context.

```sh
hermes chat -q "Which region had the highest revenue growth in sales.csv?"
```"""
    return f"""Install OpenCode (training and evaluation used 1.19.5):

```sh
npm install -g opencode-ai@1.19.5
```

Add the server to `~/.config/opencode/opencode.json`:

```json
{{
  "$schema": "https://opencode.ai/config.json",
  "provider": {{
    "local": {{
      "npm": "@ai-sdk/openai-compatible",
      "options": {{ "baseURL": "{url}", "apiKey": "dummy" }},
      "models": {{ "{served}": {{}} }}
    }}
  }}
}}
```

```sh
opencode run -m local/{served} "Which region had the highest revenue growth in sales.csv?"
```"""


def llama_serve(model: str, repo: str, gguf_file: str, served: str) -> str:
    """Download and `llama serve` commands for the GGUF adapter on a GGUF of the base, as the LFM2.5 GGUF cards give them."""
    spec = MODELS[model]
    twil = model == "webAI-Official/TwIL-8B"
    template = f"\nhf download harness-hub/{repo} chat_template.jinja --local-dir ." if twil else ""
    return f"""```sh
hf download {spec['gguf_base'][0]} {spec['gguf_base'][1]} --local-dir .
hf download harness-hub/{repo}-GGUF {gguf_file} --local-dir .{template}

llama serve -m {spec['gguf_base'][1]} --lora {gguf_file} \\
    {'--chat-template-file chat_template.jinja ' if twil else ''}-c 65536 --port 8080 --alias {served}
```"""


def card(model: str, harness: str, step: int, repo: str, run: pathlib.Path, adapter_config: dict) -> str:
    spec, h = MODELS[model], HARNESSES[harness]
    short = model.split("/")[1]
    served = f"{short.lower().split('-')[0]}-harbor-{harness}"
    results = {}
    for tag in SPLITS:
        base = ROOT / "eval" / f"{label(model)}_{tag}"
        adapter = ROOT / "eval" / f"runs_{run.name}_checkpoint-{step}_{tag}"
        # A traj2envs eval from before launcher_eval.py cleared its task folder graded SmolDataEnvs tasks: leave it out
        wrong = tag == "traj2envs-heldout" and any(
            SMOL_TASK.fullmatch(t) for folder in (base, adapter) for t in pairs(folder, harness)
        )
        if base.is_dir() and adapter.is_dir() and not wrong:
            results[tag] = paired(base, adapter, harness)
        elif wrong:
            print(f"[release] {repo}: leaving out {tag}, which graded SmolDataEnvs tasks", flush=True)
    main = results["final-heldout"]
    smol, traj = tasks_seen(run, step, spec["smol_tasks"])
    final = step == spec["max_steps"]

    significant = abs(main["delta"]) > main["ci"]
    accuracy = (
        f"solves {abs(main['delta']):.1f} points {'more' if main['delta'] > 0 else 'fewer'} tasks than the base model"
        if significant
        else "solves tasks about as often as the base model"
    )
    calls = f", with {abs(main['calls']):.0f}% {'fewer' if main['calls'] < 0 else 'more'} tool calls on the tasks both solve"
    # The second evaluation, on harder tasks of another kind, gets its own sentence: the headline is about SmolDataEnvs
    other = results.get("traj2envs-heldout")
    harder, family = "", "Gains may not carry over to other kinds of work."
    if other:
        if abs(other["delta"]) > other["ci"]:
            verdict = f"scores {abs(other['delta']):.1f} points {'higher' if other['delta'] > 0 else 'lower'} than the base model"
        else:
            verdict = f"is within noise of the base model ({other['delta']:+.1f} ± {other['ci']:.1f} points)"
        harder = (
            f" On harder repository tasks rebuilt from real agent sessions ([traj2envs](https://huggingface.co/datasets/"
            f"{TRAJ2ENVS})), it {verdict}."
        )
        if other["delta"] <= other["ci"]:
            family = "On the traj2envs repository tasks (second row), it does not improve on the base model."
    rows = []
    for tag, r in results.items():
        if r is None:
            continue
        rows.append(
            f"| {SPLITS[tag].split(' (')[0]} | {r['n']} | {100 * r['base']:.1f}% | {100 * r['adapter']:.1f}% "
            f"| {r['delta']:+.1f} ± {r['ci']:.1f} | "
            + (f"{r['calls']:+.0f}% ({r['both']} task{'' if r['both'] == 1 else 's'})" if r["calls"] is not None else "no task solved by both")
            + " |"
        )
    chosen = (
        f"Step {step} is the final checkpoint of the run."
        if final
        else f"Step {step} of {spec['max_steps']} was picked by looking at the checkpoints' scores on this same evaluation, so "
        "the difference above is optimistic."
    )
    if model == "LiquidAI/LFM2.5-24B-A2B" and harness == "hermes":
        chosen += " The run stopped at step 68, when the training job reached its time limit."
    datasets = [SMOL] + ([TRAJ2ENVS] if traj else [])
    trained = f"{smol} [SmolDataEnvs](https://huggingface.co/datasets/{SMOL}) tasks" + (
        f" and {traj} [traj2envs](https://huggingface.co/datasets/{TRAJ2ENVS}) tasks" if traj else ""
    )

    serve_extra = ""
    if model == "LiquidAI/LFM3-1.7B":
        serve_extra = (
            "\n\nLFM3 was not supported by a vLLM release when we trained. Training and evaluation used vLLM at commit "
            "`fac2ce2eb3633c44a104a66dbb30d0e6c7f4493e` with `lfm3.py`, `registry.py` and `causal_conv1d.py` taken from "
            f"[atmikshetty/vllm@5f67fbc]({LFM3_VLLM}). With a vLLM version that supports `Lfm3ForCausalLM`, the command "
            "above is all you need."
        )
    if model == "webAI-Official/TwIL-8B":
        serve_extra = (
            "\n\n`chat_template.jinja` is in this repo (`hf download harness-hub/"
            f"{repo} chat_template.jinja --local-dir .`): it is the template training and evaluation served TwIL with."
        )
    license_note = (
        "\n- **Non-commercial license.** TwIL-8B is released under the webAI non-commercial license, and so is this "
        "adapter."
        if model == "webAI-Official/TwIL-8B"
        else ""
    )
    traj_note = (
        "\n- **traj2envs.** This checkpoint never reached the traj2envs tasks in training, so its traj2envs result "
        "measures transfer from SmolDataEnvs."
        if "traj2envs-heldout" in results and results["traj2envs-heldout"] and not traj
        else ""
    )
    gguf_file = f"{short}-harbor-{harness}-lora-F16.gguf"
    datasets_yaml = "".join(f"\n  - {d}" for d in datasets)
    return f"""---
base_model: {model}
library_name: peft
license: other
license_name: {spec['license'][0]}
license_link: {spec['license'][1]}
datasets:{datasets_yaml}
tags:
  - trl
  - grpo
  - async-grpo
  - lora
  - agents
  - harbor
  - openenv
  - {harness}
---

# {short} · Harbor · {h['name']} (LoRA)

![](hero.png)

A LoRA adapter for [{model}](https://huggingface.co/{model}), trained with reinforcement learning to work as the model
behind {h['agent']} on data-analysis tasks.

Each training rollout is a full {h['name']} session in a remote sandbox: the agent reads the task, runs shell and Python
tools against the task's data files, and answers. A verifier then grades the answer. The adapter was trained on those
grades with TRL's asynchronous GRPO trainer.

**In short: this checkpoint {accuracy}{calls}.**{harder}

## Results

Evaluated with the {h['name']} harness, one attempt per task at temperature 0.8, paired against the base model on the same
tasks. The interval is 95%; tool calls are compared on the tasks both solved.

| Tasks | n | Base model | This adapter (step {step}) | Difference (points) | Tool calls |
|---|---|---|---|---|---|
{chr(10).join(rows)}

The main evaluation is the first row: {SPLITS['final-heldout']}. {chosen}

## Use with {h['name']}

### 1. Serve the adapter with vLLM

```sh
vllm serve {model} \\
    --enable-lora --max-lora-rank {adapter_config['r']} \\
    --lora-modules {served}=harness-hub/{repo} \\
    --enable-auto-tool-choice {spec['vllm_flags']} \\
    --max-model-len 131072
```

This is the configuration used in training and evaluation.{serve_extra}

### 2. Point {h['name']} at it

{use_section(harness, served, 8000)}

## Use with llama.cpp

A GGUF version of this adapter is in
[harness-hub/{repo}-GGUF](https://huggingface.co/harness-hub/{repo}-GGUF). It runs on top of a GGUF of the base model:

{llama_serve(model, repo, gguf_file, served)}

{pi_llama(served) if harness == "pi" else f"Then use the {h['name']} configuration above with `http://localhost:8080/v1`."}

The GGUF version has not been re-evaluated.

## Training

| | |
|---|---|
| Method | [AsyncGRPO](https://huggingface.co/docs/trl/main/en/async_grpo_trainer) (TRL, experimental), LoRA |
| Environment | [Harbor](https://github.com/laude-institute/harbor) tasks served by [OpenEnv](https://github.com/huggingface/OpenEnv), rollouts in HF sandboxes, tool calls screened by [safeagents](https://github.com/huggingface/safeagents) |
| Harness | {h['name']} |
| Tasks trained on, up to this checkpoint | {trained} |
| Reward | the task verifier's `correctness` (falls back to `reward`), plus a tool-efficiency bonus of weight 0.1 |
| Steps | {step} (this checkpoint), of a {spec['max_steps']}-step run |
| Learning rate | 1e-5 |
| LoRA | r = {adapter_config['r']}, alpha = {adapter_config['lora_alpha']}, all linear layers |
| Rollouts | 8 per task, temperature 0.8, {spec['rollouts']} |
| Batch | 4 micro-batches of up to {spec['token_budget']} tokens per step, rollouts up to 4 policy versions stale |
| Hardware | {spec['hardware']} |

The training script is
[`examples/async_grpo_harbor`](https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor) in TRL.

## Limitations

- **Small evaluation.** {main['n']} tasks put the 95% interval on the paired pass@1 difference at ±{main['ci']:.1f} points.
- **One task family.** Training and the main evaluation are on data-analysis tasks. {family}{traj_note}
- **One harness.** The adapter was trained inside {h['name']}'s prompts and tools. With another agent, expect it to
  behave like the base model, or worse.{license_note}
"""


def gguf_card(model: str, harness: str, repo: str, adapter_card: str) -> str:
    spec, h = MODELS[model], HARNESSES[harness]
    short = model.split("/")[1]
    gguf_file = f"{short}-harbor-{harness}-lora-F16.gguf"
    summary = re.search(r"\*\*In short: this checkpoint (.*)\.\*\*", adapter_card)[1]
    served = f"{short.lower().split('-')[0]}-harbor-{harness}"
    return f"""---
base_model: harness-hub/{repo}
license: other
license_name: {spec['license'][0]}
license_link: {spec['license'][1]}
tags:
  - gguf
  - llama.cpp
  - lora
  - agents
  - harbor
  - {harness}
---

# {short} · Harbor · {h['name']} (LoRA, GGUF)

![](hero.png)

The GGUF version of [harness-hub/{repo}](https://huggingface.co/harness-hub/{repo}), a LoRA adapter for
[{model}](https://huggingface.co/{model}) trained with reinforcement learning inside {h['agent']}, for
[llama.cpp](https://github.com/ggml-org/llama.cpp).

In short, the adapter {summary}. The [original adapter card](https://huggingface.co/harness-hub/{repo}) describes the
training and the evaluation.

`{gguf_file}` is the adapter only. It runs on top of a GGUF of the base model.

## Run

### 1. Download and serve

{llama_serve(model, repo, gguf_file, served)}

The adapter was trained on the BF16 weights. The closer the base is to them, the closer you get to the trained behavior.
`Q8_0` is a good default.

### 2. Point {h['name']} at it

{pi_llama(served) if harness == "pi" else use_section(harness, served, 8080)}

## Conversion

Converted from the PEFT adapter with llama.cpp's `convert_lora_to_gguf.py`, at F16:

```sh
python llama.cpp/convert_lora_to_gguf.py <adapter dir> --base <{model} config dir> --outtype f16
```

## Limitations

- **Not re-evaluated in GGUF.** The scores on the original adapter card come from vLLM at BF16. This file has not been
  evaluated through llama.cpp, and a quantized base will move the results further.
"""


def llama_cpp() -> pathlib.Path:
    """A llama.cpp source tree, for its LoRA converter."""
    target = pathlib.Path("llama.cpp-master")
    if not target.exists():
        archive, _ = urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(".", filter="data")
    return target.resolve()


def main() -> None:
    push = "--push" in sys.argv[1:]
    # Rewrites the cards of repos already pushed, from the eval results as they are now; nothing else is touched
    cards_only = "--cards" in sys.argv[1:]
    api = HfApi()
    converter = None if cards_only else llama_cpp()
    for model, harness, step, repo in RELEASES:
        spec = MODELS[model]
        name = model.split("/")[1]
        # A rerun after a failure resumes: repos already on the Hub are left as they are
        missing = [r for r in (f"{ORG}/{repo}", f"{ORG}/{repo}-GGUF") if not api.repo_exists(r)]
        if push and not missing and not cards_only:
            print(f"[release] {repo} and its GGUF are already on the Hub, skipping", flush=True)
            continue
        runs = [p for p in (ROOT / "runs").iterdir() if re.fullmatch(rf"{re.escape(name)}-{harness}-{spec['job']}-[0-9a-f]+", p.name)]
        assert len(runs) == 1, f"{model} {harness}: {runs}"
        checkpoint = runs[0] / f"checkpoint-{step}"
        out, out_gguf = ROOT / "release" / repo, ROOT / "release" / f"{repo}-GGUF"
        for folder in (out, out_gguf):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)

        for f in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            if (checkpoint / f).exists():
                shutil.copy(checkpoint / f, out / f)
        if model == "webAI-Official/TwIL-8B":
            shutil.copy(ROOT / "twil_chat_template.jinja", out / "chat_template.jinja")
        for folder in (out, out_gguf):
            shutil.copy(ROOT / "release" / "hero.png", folder / "hero.png")
        adapter_config = json.loads((out / "adapter_config.json").read_text())
        text = card(model, harness, step, repo, runs[0], adapter_config)
        (out / "README.md").write_text(text)
        (out_gguf / "README.md").write_text(gguf_card(model, harness, repo, text))
        if cards_only:
            for repo_id, folder in ((f"{ORG}/{repo}", out), (f"{ORG}/{repo}-GGUF", out_gguf)):
                if repo_id not in missing:
                    api.upload_file(path_or_fileobj=folder / "README.md", path_in_repo="README.md", repo_id=repo_id, commit_message="Update the model card")
                    print(f"[release] updated the card of https://huggingface.co/{repo_id}", flush=True)
            continue

        # Only the base's config and tokenizer are needed, not its weights. Without the weight index too: llama.cpp would
        # then try to open every shard it lists
        base = snapshot_download(
            model, allow_patterns=["*.json", "*.model", "*.txt", "*.py"], ignore_patterns=["*.index.json"]
        )
        gguf = out_gguf / f"{name}-harbor-{harness}-lora-F16.gguf"
        subprocess.run(
            [sys.executable, str(converter / "convert_lora_to_gguf.py"), str(out), "--base", base, "--outtype", "f16", "--outfile", str(gguf)],
            check=True,
            env={**os.environ, "PYTHONPATH": str(converter / "gguf-py")},
        )  # fmt: skip
        print(f"[release] staged {out} and {out_gguf}", flush=True)

        if push:
            for repo_id, folder in ((f"{ORG}/{repo}", out), (f"{ORG}/{repo}-GGUF", out_gguf)):
                if repo_id not in missing:
                    continue
                api.create_repo(repo_id, private=True, exist_ok=True)
                api.upload_folder(repo_id=repo_id, folder_path=folder, commit_message=f"{name} {harness} adapter, step {step}")
                print(f"[release] pushed https://huggingface.co/{repo_id}", flush=True)

    if push and not cards_only:
        # Once every repo exists. Both calls accept what is already there, so a rerun completes a collection a failed run
        # started
        for model, title in COLLECTIONS.items():
            slug = api.create_collection(
                title,
                namespace=ORG,
                description="A collection of models trained with RL on specific adapters for more efficient agentic development",
                private=True,
                exists_ok=True,
            ).slug
            for repo in [repo for m, _, _, repo in RELEASES if m == model]:
                for repo_id in (f"{ORG}/{repo}", f"{ORG}/{repo}-GGUF"):
                    api.add_collection_item(slug, repo_id, "model", exists_ok=True)
            print(f"[release] collection https://huggingface.co/collections/{slug}", flush=True)


if __name__ == "__main__":
    main()
