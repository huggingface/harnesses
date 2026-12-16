---
id: harness-adapters/Nanbeige4.3-3B
title: Nanbeige4.3-3B harness adapter for pi
type: recipe
project: harness-adapters
model_id: Nanbeige/Nanbeige4.3-3B
trainers:
- AsyncGRPOTrainer
platforms:
- hf_jobs
gpus:
- H200
verified:
  hf_jobs: false
trl_source:
- Released TRL
tags:
- lora
- agentic-rl
- harbor
- safeagents
date_added: '2026-12-14'
url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/index.html
markdown_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/index.md
json_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/recipe.json
yaml_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/recipe.yaml
hub_tree: https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Nanbeige4.3-3B
---

# Nanbeige/Nanbeige4.3-3B — Harness adapters

Train a LoRA adapter for pi with async GRPO on UltraTerminal. With a binary reward and thinking enabled, the original step-40 adapter raised Terminal-Bench 2.1 pass@1 from 46.0% to 58.0%.

## Summary & Links

- **Recipe ID:** `harness-adapters/Nanbeige4.3-3B`
- **Model:** [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
- **Project:** [Harness adapters](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.md)
- **Trainers:** `AsyncGRPOTrainer`
- **Harnesses:** `pi`
- **GPUs:** H200
- **Platforms:** HF Jobs
- **Interactive command builder:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/index.html
- **Structured JSON:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/recipe.json
- **Recipe YAML:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/recipe.yaml
- **Space files:** https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Nanbeige4.3-3B

## Quickstart Commands

### Train on HF Jobs (not run as written yet · h200x8 for training (6 vLLM, 2 DDP), h200x4 for evaluation)

```bash
hf download trl-lib/trl-recipes --repo-type space --include "recipes/harness-adapters/*" --local-dir trl-recipes
cd trl-recipes/recipes/harness-adapters/Nanbeige4.3-3B
STOP_AFTER=40 \
BUCKET="<your user>/<bucket>" \
bash train_hf_jobs.sh
```

### Evaluate on HF Jobs (not run as written yet · h200x8 for training (6 vLLM, 2 DDP), h200x4 for evaluation)

```bash
hf download trl-lib/trl-recipes --repo-type space --include "recipes/harness-adapters/*" --local-dir trl-recipes
cd trl-recipes/recipes/harness-adapters/Nanbeige4.3-3B
BENCH=tbfull \
CHECKPOINT=base \
BUCKET="<your user>/<bucket>" \
bash eval_hf_jobs.sh
```

## Guide

We trained a LoRA adapter for [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) inside
[pi](https://github.com/earendil-works/pi) with async GRPO. The reward was binary. A rollout earned 1
for passing the task's tests and 0 for failing. We gave no bonus for shorter answers or fewer tool calls.
The adapter still solved more tasks and used fewer output tokens on the tasks both models solved.

## Why step 40?

We evaluated the base model and checkpoints 20, 40, 60 and 80 in pi with thinking enabled and one
attempt per task. We chose the [step-40 adapter](https://huggingface.co/harness-hub/Nanbeige4.3-3B-pi-adapted)
(access required) because it had the highest average pass@1 across these two benchmarks.

| Benchmark | Base | Step 40 |
|---|---:|---:|
| [Terminal-Bench 2.1](https://huggingface.co/datasets/harborframework/terminal-bench-2.1) | 46.0% (40/87) | **58.0% (51/88)** |
| SWE-bench Pro (hard 51) | 35.3% (18/51) | **43.1% (22/51)** |

The denominators count graded tasks. On the 86 Terminal-Bench tasks graded for both models, the adapter
solved 50 and the base solved 39. That's a **net gain of 11 tasks** (+12.8 percentage points).
On SWE-bench Pro, the adapter solved 9 tasks the base missed and lost 5 that the base solved.

On the 34 Terminal-Bench tasks both models solved, mean output fell from 24.6k to 22.5k tokens.
On the 13 shared SWE-bench Pro solves it fell from 61.7k to 47.4k tokens, a **23% reduction**.

## How we chose the tasks

We started with 1,685 training tasks from [UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal)
(`hard`). We removed 136 with unreliable grades, 144 that always passed and 93 with no passes in at least
14 attempts. Of the 1,312 remaining tasks, we prioritized the 595 with both passes and failures. When all
eight rollouts get the same reward, GRPO drops the group. Timeouts and tool calls blocked by safeagents
count as failures. We leave rollouts unscored when the verifier fails to run or reports an empty test suite.

The original schedule had 2,048 entries across five domains. The [downloadable list](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/train_tasks.txt)
omits the security tasks and keeps the order and repeats for the other four domains. It has **1,793 entries
from 831 distinct tasks**. The scores above are from the original run.

## Train on HF Jobs

Use an existing private bucket and an `hf` login with access to Jobs, Sandboxes and the bucket. From this
folder, preview the job without uploading files or reserving GPUs.

```sh
export BUCKET="your-user/your-bucket"
DRY_RUN=1 bash train_hf_jobs.sh
```

Run `bash train_hf_jobs.sh` to submit one paid `h200x8` job. Six GPUs serve rollouts with vLLM and two
train the adapter. The command builder's smoke run (`MAX_STEPS=2`) uses the same eight GPUs for two
updates and adds `-smoke` to the run name.

Each HF Sandbox needs network access to reach the model. [prepare_data.py](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/prepare_data.py) adapts
the tasks to prebuilt images, runs MiMo Code grading in the task container and skips the offline-only
network test on affected training tasks.

**Keep the 100-step schedule.** The launcher saves every 20 steps and stops at `STOP_AFTER=40`.
At step 40 the learning rate was still `1.16e-5`. A 40-step schedule would have lowered it to `3e-6` by then.
The model processed 159.8M tokens through step 40, including 52.5M completion tokens that contributed to the loss.

| Setting | Training run |
|---|---|
| LoRA | Rank 32, alpha 64, attention and MLP projections in all 22 layers |
| Rollouts | 8 per task, 192 in flight, at most 4 policy updates behind |
| Limits | 98,304 tokens per window, 20,480 per turn, 80 agent steps, 40 minutes |
| Batch | 24 gradient accumulation steps per GPU, 48 packed rows per update |
| Optimizer | AdamW, 5 warmup steps to `1.5e-5`, cosine decay to `3e-6` at step 100 |
| GRPO | Lower clip 0.20, upper clip 0.28, `score_centering=False` |

## Evaluate

Use the same bucket for both commands. The first evaluates the base model. The second requires your saved
step-40 checkpoint. Each submits a paid `h200x4` job. Set `DRY_RUN=1` to preview either command.

```sh
CHECKPOINT=base bash eval_hf_jobs.sh
CHECKPOINT=40 bash eval_hf_jobs.sh
```

The default benchmark is Terminal-Bench 2.1. Use `CHECKPOINT=adapter` to evaluate the reference adapter
directly if you have access. Set `BENCH=sbp` for the restricted SWE-bench Pro hard-51 subset.
Both models use temperature 1.0, `top_p=1.0`, a 131,072-token context, 20,480 tokens per turn, 100 agent
steps and a two-hour timeout per task.

The bucket stores adapters in `runs/<run>/checkpoint-40/` and results in `eval/<run>/`. Check `summary.json`
for coverage and `pairs/` for individual tasks. `RUN_NAME` defaults to `Nanbeige4.3-3B-pi`. Use the same
name for training and evaluation. To continue a run, set `RESUME_STEP` to a saved step and `STOP_AFTER` to
a later one.

## What Nanbeige needs

- **Preserve previous turns.** [prepare_model.py](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/prepare_model.py) keeps whitespace around reasoning and
  tool calls intact. With `enable_thinking` and `preserve_thinking` on, pi sends the same token prefix back
  after each tool result. Training disables automatic context compaction.
- **Keep the KV cache in BF16.** Uncalibrated FP8 caused repetition on the first turn. Use
  `--kv-cache-dtype auto` with BF16 weights and the `qwen3` and `qwen3_coder` parsers.
- **Account for the two loops.** Nanbeige runs each decoder layer twice. The trainer uses a static DDP
  graph and passes the tree attention indices through both loops during gradient checkpointing.

See the [shared setup](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/README.md) and [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/recipe.yaml) for all settings and version pins.

## Hyperparameters

| Parameter | Value |
|---|---|
| `harness` | `pi` |
| `reward_mode` | `binary` |
| `lora_r` | `32` |
| `lora_alpha` | `64` |
| `lora_dropout` | `0` |
| `lora_target_modules` | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| `optim` | `adamw_torch` |
| `learning_rate` | `1.5e-5` |
| `lr_scheduler_type` | `cosine_with_min_lr` |
| `min_lr_rate` | `0.2` |
| `warmup_steps` | `5` |
| `max_steps` | `100` |
| `save_steps` | `20` |
| `stop_after` | `40` |
| `per_device_train_batch_size` | `1` |
| `gradient_accumulation_steps` | `24` |
| `num_generations` | `8` |
| `max_inflight` | `192` |
| `max_staleness` | `4` |
| `score_centering` | `false` |
| `epsilon` | `0.2` |
| `epsilon_high` | `0.28` |
| `thinking` | `true` |
| `preserve_thinking` | `true` |
| `pi_compaction` | `false` |
| `temperature` | `1` |
| `top_p` | `1` |
| `max_completion_length` | `20,480` |
| `max_model_len` | `98,304` |
| `token_budget` | `98,304` |
| `agent_step_limit` | `80` |
| `agent_timeout_s` | `2,400` |
| `seed` | `42` |

### Serving (vLLM)

| Setting | Value |
|---|---|
| `version` | `0.35.0` |
| `dtype` | `bfloat16` |
| `kv_cache_dtype` | `auto` |
| `tool_call_parser` | `qwen3_coder` |
| `reasoning_parser` | `qwen3` |
| `extra_args` | `--trust-remote-code, --enable-auto-tool-choice, --enable-prefix-caching` |

### Hardware

- **HF Jobs:** h200x8 for training (6 vLLM, 2 DDP), h200x4 for evaluation (untested)

## Datasets

### Training

- [`harness-hub/UltraTerminal@bcf9795872190c41f407e20f54dbb053e0b2c298`](https://huggingface.co/datasets/harness-hub/UltraTerminal)

### Evaluation

| Benchmark | Details |
|---|---|
| `tbfull` | harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb, 89 tasks |
| `sbp` | burtenshaw/swebench-pro-v2-hard51-harbor@c2b27c1d5352ff1b48ace773750aa8204dde002a, 51 tasks, access required |

## TRL Version

Runs on released TRL `1.20.0` from PyPI.

```bash
pip install "trl[peft]==1.20.0"
```

## Files

- [`train_hf_jobs.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/train_hf_jobs.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/train_hf_jobs.sh))
- [`eval_hf_jobs.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/eval_hf_jobs.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/eval_hf_jobs.sh))
- [`recipe.yaml`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/recipe.yaml) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/recipe.yaml))
- [`async_grpo_nanbeige.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/async_grpo_nanbeige.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/async_grpo_nanbeige.py))
- [`launcher_eval_nanbeige.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/launcher_eval_nanbeige.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/launcher_eval_nanbeige.py))
- [`launcher_train_nanbeige.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/launcher_train_nanbeige.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/launcher_train_nanbeige.py))
- [`prepare_data.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/prepare_data.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/prepare_data.py))
- [`prepare_model.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/prepare_model.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/prepare_model.py))
- [`train_tasks.txt`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/train_tasks.txt) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Nanbeige4.3-3B/train_tasks.txt))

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
