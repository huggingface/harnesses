---
id: harness-adapters/Inkling-2-Mini
title: Inkling 2 Mini harness adapters
type: recipe
project: harness-adapters
model_id: thinkingmachines/Inkling-2-Mini
trainers:
- AsyncGRPOTrainer
platforms:
- hf_jobs
gpus:
- H200
- B200
verified:
  hf_jobs: false
trl_source:
- TRL main
tags:
- lora
- agentic-rl
- harbor
- safeagents
- multi-harness
- live
date_added: '2026-11-25'
url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.html
markdown_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.md
json_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/recipe.json
yaml_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/recipe.yaml
hub_tree: https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Inkling-2-Mini
released_collection: https://huggingface.co/collections/harness-hub/inkling-2-mini-harness-adapters-6b123a3810ba76a518e8d6f3
---

# thinkingmachines/Inkling-2-Mini — Harness adapters

LoRA adapters for six agent harnesses on Inkling 2 Mini, trained with async GRPO. Released at reasoning effort high: pi, Hermes, Codex, oh-my-pi, OpenCode and DeepSeek Harness (+ GGUF). PRESET=<harness>-adapted reruns a released adapter (b200x4); the default effort-none runs one h200x2 job per harness.

## Summary & Links

- **Recipe ID:** `harness-adapters/Inkling-2-Mini`
- **Model:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **Project:** [Harness adapters](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.md)
- **Trainers:** `AsyncGRPOTrainer`
- **Harnesses:** `pi`, `hermes`, `codex`, `oh-my-pi`, `opencode`, `deepseek-harness`
- **GPUs:** H200, B200
- **Platforms:** HF Jobs
- **Released models collection:** https://huggingface.co/collections/harness-hub/inkling-2-mini-harness-adapters-6b123a3810ba76a518e8d6f3
- **Interactive command builder:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.html
- **Structured JSON:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/recipe.json
- **Recipe YAML:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/recipe.yaml
- **Space files:** https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Inkling-2-Mini

## Quickstart Commands

### Train on HF Jobs (not run as written yet · h200x2 per harness, 32768-token window; b200x4 for the presets (65536-token window))

```bash
hf download trl-lib/trl-recipes --repo-type space --include "recipes/harness-adapters/*" --local-dir trl-recipes
cd trl-recipes/recipes/harness-adapters/Inkling-2-Mini
HARNESS=pi \
PRESET=pi-adapted \
BUCKET="<your user>/<bucket>" \
bash train_hf_jobs.sh
```

### Evaluate on HF Jobs (not run as written yet · h200x2 per harness, 32768-token window; b200x4 for the presets (65536-token window))

```bash
hf download trl-lib/trl-recipes --repo-type space --include "recipes/harness-adapters/*" --local-dir trl-recipes
cd trl-recipes/recipes/harness-adapters/Inkling-2-Mini
BENCH=tbfull \
EFFORT=high \
TEMPERATURE=1.0 \
EVALS=pi@pi:base \
BUCKET="<your user>/<bucket>" \
bash eval_hf_jobs.sh
```

## Guide

LoRA adapters on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), one per
harness. Collection: [harness-hub/inkling-2-mini-harness-adapters](https://huggingface.co/collections/harness-hub/inkling-2-mini-harness-adapters).
Shared setup: [../README.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/README.md). Every setting: [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/recipe.yaml).

## Released adapters

All at reasoning effort high, temperature 1.0, trained on 4 B300 GPUs. Results are paired against the base model under
the same harness; tokens are output tokens per solved task. Each has a `-GGUF` version.

| Harness | Adapter | Step | Headline result (base → adapter) | Tokens | Preset |
|---|---|---|---|---|---|
| pi | [Inkling-2-Mini-pi-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) | 100 | Terminal-Bench 2.1 pass@3 56.2 → 70.8%, avg@3 44.2 → 56.9%; SWE-bench Pro 66.7 → 70.6% | −40% | `pi-adapted` |
| Hermes | [Inkling-2-Mini-hermes-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-hermes-adapted) | 180 | SWE-bench Pro pass@3 72.0 → 84.0%; Terminal-Bench 2.1 pass@3 69.8 → 73.3% | −40% | none |
| Codex | [Inkling-2-Mini-codex-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-codex-adapted) | 200 | SWE-bench Pro pass@3 66.0 → 74.0%, avg@3 46.7 → 60.7%; Terminal-Bench 2.1 pass@3 64.6 → 65.8% | −44% | `codex-adapted` |
| oh-my-pi | [Inkling-2-Mini-omp-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-omp-adapted) | 180 | SWE-bench Pro pass@3 78.0 → 84.0%; Terminal-Bench 2.1 pass@3 69.0 → 71.8% | −41% | `omp-adapted` |
| OpenCode | [Inkling-2-Mini-opencode-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted) | 180 | SWE-bench Pro pass@1 47.1 → 64.7%; Terminal-Bench 2.1 56.1 → 57.3% | −30% | `opencode-adapted` |
| DeepSeek Harness | [Inkling-2-Mini-dsh-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-dsh-adapted) | 140 | SWE-bench Pro pass@1 66.0 → 68.0%; Terminal-Bench 2.1 50.6 → 51.7% | −15 to −20% | `dsh-adapted` |

Also released: [Inkling-2-Mini-pi-adapted-preview](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-preview)
(pi, effort none, step 200). Hermes has no preset: its task mix and tool budget (15) differ from the others'. Full
results in each model card.

## Train

```sh
BUCKET=<user>/<bucket> PRESET=codex-adapted bash train_hf_jobs.sh
```

| Variable | Pick | Default |
|---|---|---|
| `PRESET` | a released adapter's settings (table above), or `effort-none` | `effort-none` |
| `HARNESS` | `pi`, `hermes`, `codex`, `oh-my-pi`, `opencode`, `deepseek-harness` | the preset's, else `pi` |
| `MAX_STEPS` | steps to train | the preset's released step, else 1,000 |
| `GPU`, `TRAIN_GPUS` | job GPU type and trainer GPUs (vLLM gets one more) | presets: `b200`, 3 (b200x4); else `h200`, 1 (h200x2) |
| `EFFORT` | `none`, `low`, `medium`, `high` | presets: `high`; else `none` |
| `TASK_IDS`, `N_TASKS` | task list in this folder, and how many | presets: [filtered_tasks.txt](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/filtered_tasks.txt), 989 (pi: [pi_adapted_tasks.txt](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/pi_adapted_tasks.txt), 1,431) |
| `TRL_COMMIT` | huggingface/trl commit installed over the launcher's TRL | `bcd020ca` (main) |

Any variable overrides the preset; `train_hf_jobs.sh`'s header lists the rest (`TEMPERATURE`, `GRAD_ACCUM`,
`TOKEN_BUDGET`, `MAX_INFLIGHT`, `SPLIT`, `MIX_SPLIT`, `TRAIN_EXTRA`). The presets have not run as written on HF Jobs:
the released runs had vLLM on 2 GPUs (tensor parallel) and the trainer on 2.

| | Presets (released adapters) | `effort-none` |
|---|---|---|
| Tasks | [UltraTerminals](https://huggingface.co/datasets/harness-hub/UltraTerminals) `@24e4ce50`, coding (SWE-smith, Tasksmith) + Cedar/OpenFGA cyber, interleaved | scale800 (750) + TermGrade (300), interleaved |
| Reasoning effort / temperature | high / 1.0 | none / 0.8 |
| Window / output tokens per call | 65,536 / 32,768 | 32,768 / 8,192 |
| Gradient accumulation / in flight | 16 / 96 | 32 / 64 |
| Reward on solved rollouts | + 0.1 × clip(1 − tool calls / 30, 0, 1) − 0.2 × min(1, tokens / 65,536) | + 0.1 tool-efficiency bonus |
| Hardware on HF Jobs | b200x4 | h200x2 |
| Common | LoRA r32 α64 on attention q/k/v/o (experts frozen), lr 2e-5, 8 rollouts, staleness 16, 50 agent steps, 1,800 s | same |

`filtered_tasks.txt` is `pi_adapted_tasks.txt` without the tasks the pi run solved every time.

## Evaluate

```sh
BUCKET=<user>/<bucket> BENCH=tbfull EFFORT=high TEMPERATURE=1.0 EVALS="codex@codex:base codex@codex:200" bash eval_hf_jobs.sh
```

| Variable | Pick | Default |
|---|---|---|
| `EVALS` | `<run folder part>@<harness>:<step or base>`, space-separated; one h200 job each | required |
| `BENCH` | `tbfull` (Terminal-Bench 2.1, 89 tasks, 1 h) or `sbp` (SWE-bench Pro hard 51, 2 h) | `tbfull` |
| `EFFORT` | `none`, `default`, or a level (`high` as the released adapters, `max` for DeepSeek Harness) | `none` |
| `TEMPERATURE` | 1.0 as in training | 0.8 |

Checkpoints are read from the bucket's `runs/`. `eval_listener_hf.sh` schedules an hourly eval of the newest one.

## What Inkling needs

- **TRL** main at `bcd020ca`, no patch: Inkling 2 tree packing and adapter-only LoRA sync. `async_grpo_harbor.py`
  renames each synced adapter to vLLM's Inkling module names (`llm`, `attn.wq_du`, ...); checkpoints keep
  transformers' names.
- **transformers 5.24.0** (first with Inkling 2 Loop) and a **vLLM nightly** `b976fff8` (runtime LoRA, `inkling` tool and
  reasoning parsers). vLLM serves the quantized checkpoint, the trainer trains the BF16-dequantized model.
- **LoRA on attention only**: the four projections vLLM serves LoRA on for this model.
- **Effort, not `enable_thinking`**: Inkling's chat template has no thinking switch.
- **Window**: on H200, 32,768 tokens (40,960 ran out of memory on the trainer); 65,536 needs B200/B300.

## Hyperparameters

| Parameter | Value |
|---|---|
| `lora_r` | `32` |
| `lora_target_modules` | `.*language_model.*self_attn\.(q_proj|k_proj|v_proj|o_proj)\.linear` |
| `learning_rate` | `2e-5` |
| `num_generations` | `8` |
| `gradient_accumulation_steps` | `32` |
| `max_staleness` | `16` |
| `temperature` | `0.8` |
| `max_completion_length` | `8,192` |
| `max_model_len` | `32,768` |
| `token_budget` | `32,768` |
| `agent_step_limit` | `50` |
| `agent_timeout_s` | `1,800` |
| `max_inflight` | `64` |
| `tool_efficiency_weight` | `0.1` |
| `max_steps` | `1,000` |
| `save_steps` | `10` |
| `thinking` | `false` |
| `presets` | `PRESET=<pi|codex|omp|opencode|dsh>-adapted: reasoning effort high, temperature 1.0, 16 gradient-accumulation steps, 96 rollouts in flight, 65536-token window, 32768 output tokens a call, tool-efficiency bonus 0.1 x clip(1 - tool calls / 30, 0, 1), length penalty 0.2 x min(1, tokens / 65536) on correct rollouts, MAX_STEPS = the released step` |

### Serving (vLLM)

| Setting | Value |
|---|---|
| `commit` | `b976fff86af82c559b19aa676f52ea193eb0c188` |
| `tool_call_parser` | `inkling` |
| `reasoning_parser` | `inkling` |
| `extra_args` | `--enable-prefix-caching, --default-chat-template-kwargs '{"reasoning_effort": "none"}'` |

### Hardware

- **HF Jobs:** h200x2 per harness, 32768-token window; b200x4 for the presets (65536-token window) (untested)

## Datasets

### Training

- [`harness-hub/scale800-harbor@56c7f75d01f70859ec1354e97866e32a175c1a40`](https://huggingface.co/datasets/harness-hub/scale800-harbor)
- [`harness-hub/termgrade-train-harbor`](https://huggingface.co/datasets/harness-hub/termgrade-train-harbor)
- [`harness-hub/UltraTerminals@24e4ce50aeb68d33563f219613028c06c38591d2`](https://huggingface.co/datasets/harness-hub/UltraTerminals)

### Evaluation

| Benchmark | Details |
|---|---|
| `tbfull` | harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb, all 89 tasks, 3600 s and 100 steps |
| `sbp` | harness-hub/swebench-pro-v2-hard51-harbor, 7200 s and 100 steps |

## TRL Version

Runs on `huggingface/trl` main at [`bcd020ca`](https://github.com/huggingface/trl/commit/bcd020cab58b21f5b290012bd31f0cc3f6f49524).

```bash
pip install "trl @ git+https://github.com/huggingface/trl.git@bcd020cab58b21f5b290012bd31f0cc3f6f49524"
```

## Files

- [`train_hf_jobs.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/train_hf_jobs.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/train_hf_jobs.sh))
- [`eval_hf_jobs.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/eval_hf_jobs.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/eval_hf_jobs.sh))
- [`recipe.yaml`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/recipe.yaml) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/recipe.yaml))
- [`async_grpo_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/async_grpo_harbor.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/async_grpo_harbor.py))
- [`eval_listener_hf.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/eval_listener_hf.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/eval_listener_hf.py))
- [`eval_listener_hf.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/eval_listener_hf.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/eval_listener_hf.sh))
- [`filtered_tasks.txt`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/filtered_tasks.txt) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/filtered_tasks.txt))
- [`pi_adapted_tasks.txt`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/pi_adapted_tasks.txt) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Inkling-2-Mini/pi_adapted_tasks.txt))

### Shared by project

- [`scripts/async_grpo_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/async_grpo_harbor.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/async_grpo_harbor.py))
- [`scripts/atif_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/atif_harbor.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/atif_harbor.py))
- [`scripts/atif_smoldataenvs.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/atif_smoldataenvs.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/atif_smoldataenvs.py))
- [`scripts/atif_traj2envs.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/atif_traj2envs.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/atif_traj2envs.py))
- [`scripts/eval_sweep.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/eval_sweep.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/eval_sweep.py))
- [`scripts/evaluate_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/evaluate_harbor.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/evaluate_harbor.py))
- [`scripts/launcher_eval.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/launcher_eval.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/launcher_eval.py))
- [`scripts/launcher_train.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/launcher_train.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/launcher_train.py))
- [`scripts/release_adapters.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/release_adapters.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/release_adapters.py))
- [`scripts/slurm_setup.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/slurm_setup.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/scripts/slurm_setup.sh))
