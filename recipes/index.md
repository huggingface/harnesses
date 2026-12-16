---
id: harness-adapters
title: Harness adapters
type: project
trainers:
- AsyncGRPOTrainer
recipes:
- harness-adapters/Nanbeige4.3-3B
- harness-adapters/Qwen4-35B-A3B
- harness-adapters/Inkling-2-Mini
- harness-adapters/Qwen3.8-Flash-Next
- harness-adapters/LFM2.5-24B-A2B
- harness-adapters/LFM3-1.7B
- harness-adapters/Qwen3.8-27B
- harness-adapters/TwIL-8B
url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.html
markdown_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.md
hub_tree: https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters
---

# Harness adapters

- **Trainers:** `AsyncGRPOTrainer`
- **Interactive page:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.html
- **Space files:** https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters
- **All TRL Recipes index:** https://trl-lib-trl-recipes.static.hf.space/llms.txt

## Models & Recipes

| Model | Trainers | Hardware | Platforms | Markdown | Interactive Page | Recipe YAML |
|---|---|---|---|---|---|---|
| `Nanbeige/Nanbeige4.3-3B` | `AsyncGRPOTrainer` | H200 | HF Jobs | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/recipe.yaml) |
| `Qwen/Qwen4-35B-A3B` | `AsyncGRPOTrainer` | H200 | HF Jobs | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/recipe.yaml) |
| `thinkingmachines/Inkling-2-Mini` | `AsyncGRPOTrainer` | H200, B200 | HF Jobs | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/recipe.yaml) |
| `Qwen/Qwen3.8-Flash-Next` | `AsyncGRPOTrainer` | SLURM | SLURM | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-Flash-Next/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-Flash-Next/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-Flash-Next/recipe.yaml) |
| `LiquidAI/LFM2.5-24B-A2B` | `AsyncGRPOTrainer` | H200 | Local, HF Jobs | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM2.5-24B-A2B/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM2.5-24B-A2B/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM2.5-24B-A2B/recipe.yaml) |
| `LiquidAI/LFM3-1.7B` | `AsyncGRPOTrainer` | H200 | Local, HF Jobs | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM3-1.7B/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM3-1.7B/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM3-1.7B/recipe.yaml) |
| `Qwen/Qwen3.8-27B` | `AsyncGRPOTrainer` | H200, B200 | Local, HF Jobs | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-27B/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-27B/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-27B/recipe.yaml) |
| `webAI-Official/TwIL-8B` | `AsyncGRPOTrainer` | H200 | Local, HF Jobs | [index.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/TwIL-8B/index.md) | [index.html](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/TwIL-8B/index.html) | [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/TwIL-8B/recipe.yaml) |

## Guide

LoRA adapters trained with async GRPO inside an unmodified agent harness (pi, Hermes, Codex, oh-my-pi, OpenCode,
DeepSeek Harness), one adapter per model and harness, on verifiable Harbor tasks run in HF Sandboxes.
[safeagents](https://github.com/huggingface/safeagents) checks every tool call during training. Blog post:
[harness-hub/harness-adapters](https://huggingface.co/spaces/harness-hub/harness-adapters).

## Models

| Model | Harnesses | Released adapters | Runs on | Recipe |
|---|---|---|---|---|
| `Nanbeige/Nanbeige4.3-3B` | pi | [pi](https://huggingface.co/harness-hub/Nanbeige4.3-3B-pi-adapted) (step 40, access required) | HF Jobs, h200x8 for training and h200x4 for evaluation | [Nanbeige4.3-3B/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Nanbeige4.3-3B/index.md) |
| `thinkingmachines/Inkling-2-Mini` | pi, Hermes, Codex, oh-my-pi, OpenCode, DeepSeek Harness | all 6 + GGUF ([collection](https://huggingface.co/collections/harness-hub/inkling-2-mini-harness-adapters)) | HF Jobs, b200x4 (released presets) or h200x2 | [Inkling-2-Mini/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.md) |
| `Qwen/Qwen4-35B-A3B` | pi, Hermes, OpenCode | [pi](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) (soup of steps 30 + 50, every effort) | released run: 4×B300; HF Jobs scripts: h200x2 per harness (earlier setup) | [Qwen4-35B-A3B/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/index.md) |
| `Qwen/Qwen3.8-Flash-Next` | pi | none yet | SLURM only, one 8×B300 node | [Qwen3.8-Flash-Next/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-Flash-Next/index.md) |
| `Qwen/Qwen3.8-27B` | pi, Hermes, OpenCode | none | HF Jobs, h200x2 per harness (untested) | [Qwen3.8-27B/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen3.8-27B/index.md) |
| `LiquidAI/LFM2.5-24B-A2B` | pi, Hermes, OpenCode | [pi](https://huggingface.co/harness-hub/LFM2.5-24B-A2B-pi-v2) (step 170), [Hermes](https://huggingface.co/harness-hub/LFM2.5-24B-A2B-hermes-v2) (50), [OpenCode](https://huggingface.co/harness-hub/LFM2.5-24B-A2B-opencode) (160) | HF Jobs, h200x4 | [LFM2.5-24B-A2B/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM2.5-24B-A2B/index.md) |
| `LiquidAI/LFM3-1.7B` | pi, Hermes, OpenCode | [pi](https://huggingface.co/harness-hub/LFM3-1.7B-pi), [Hermes](https://huggingface.co/harness-hub/LFM3-1.7B-hermes), [OpenCode](https://huggingface.co/harness-hub/LFM3-1.7B-opencode) (step 400) | HF Jobs, h200x2 | [LFM3-1.7B/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/LFM3-1.7B/index.md) |
| `webAI-Official/TwIL-8B` (experiment) | pi, Hermes, OpenCode | [pi](https://huggingface.co/harness-hub/TwIL-8B-pi) (90), [Hermes](https://huggingface.co/harness-hub/TwIL-8B-hermes) (60), [OpenCode](https://huggingface.co/harness-hub/TwIL-8B-opencode) (100) | HF Jobs, h200x4 | [TwIL-8B/](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/TwIL-8B/index.md) |

## Settings per model

All models use rank-32 LoRA and eight rollouts per task. Nanbeige uses the binary verifier reward alone.
The released Qwen4 and Inkling adapters use tool and length terms on solved rollouts. The other recipes add a 0.1 tool-efficiency
bonus. Checkpoints are saved every 10 steps, except for Flash-Next (5) and Nanbeige (20).

| | LFM2.5-24B / LFM3-1.7B / TwIL-8B | Qwen3.8-27B | Qwen4-35B-A3B (released) | Qwen3.8-Flash-Next | Inkling 2 Mini (released) | Nanbeige4.3-3B |
|---|---|---|---|---|---|---|
| Tasks | SmolDataEnvs + traj2envs | scale800 + TermGrade | UltraTerminal hard, filtered by difficulty (447) | scale800 + TermGrade | UltraTerminals coding + cyber (989–1,431) | UltraTerminal hard |
| Learning rate | 1e-5 | 2e-5 | 2e-5 | 2e-5 | 2e-5 | 1.5e-5 peak |
| Gradient accumulation | 4 | 16 | 64 | 4 | 16 | 24 per GPU |
| Max steps | 200 / 400 / 100 | 1,000 | 50 (soup of steps 30 and 50) | 1,000 | 100–200 (the released step) | 100 (adapter at 40) |
| Thinking | template default | off | effort `high` | on | effort `high` | on, preserved |
| Temperature | 0.8 | 0.8 | 1.0 | 0.8 | 1.0 | 1.0 |
| Output tokens per call | 32,768 | 8,192 | 32,768 | 32,768 (half the window) | 32,768 | 20,480 |
| Token budget (window) | 65,536 (LFM2.5: none, 131,072 context) | 65,536 | 65,536 | 65,536 | 65,536 | 98,304 |
| Agent steps / timeout | 17 / 600 s (TwIL: 30 / 1,200 s) | 50 / 1,800 s | 50 / 1,800 s | 50 / 1,800 s | 50 / 1,800 s | 80 / 2,400 s |
| Rollouts stale at most | 4 | 16 | 16 | 16 | 16 | 4 |
| LoRA modules | all linear | attention + MLP | attention (full-attention layers) | attention | attention (experts frozen) | attention + MLP |

Each model's README explains the choices. Its `recipe.yaml` lists the full settings.

## Run

```sh
BUCKET=<user>/<bucket> bash <model>/train_hf_jobs.sh
BUCKET=<user>/<bucket> bash <model>/eval_hf_jobs.sh
```

| You need | |
|---|---|
| `hf` CLI | logged in, with HF Jobs access (pay-as-you-go credits) |
| `BUCKET` | a bucket of yours: the job mounts it on `/outputs` (runs in `runs/`, evals in `eval/`) |
| Local runs | `<model>/train_local.sh`, `eval_local.sh` (LFM, TwIL, Qwen3.8-27B): `uv`, `HF_TOKEN`, the GPUs above. Untested |

Each script uploads what the job reads (training script, safeagents plugin, task lists) to the bucket and submits the job
detached. Each recipe's README lists its own variables (harness, preset, steps, hardware).

## Layout

```
scripts/                  shared launchers, trainers and plugins
  launcher_train.py       one job: vLLM (base + every adapter version), OpenEnv Harbor servers, the AsyncGRPO trainer(s)
  launcher_eval.py        the same for evaluation (base and checkpoints on one vLLM)
  async_grpo_harbor.py    the training script; evaluate_harbor.py, the eval client
  atif_*.py               safeagents plugins
<model>/
  recipe.yaml             hyperparameters, datasets, hardware, released checkpoints, TRL / vLLM / transformers versions
  train_*.sh, eval_*.sh   the launch scripts; trl.patch when the recipe runs on a TRL fork
```

The shared launchers use PEP 723 so `hf jobs uv run` installs their dependencies. They require the pinned
OpenEnv commit or later. Nanbeige uses its own launchers for the looped model and multi-GPU rollouts.

## Shared Scripts

- [`scripts/async_grpo_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/async_grpo_harbor.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/async_grpo_harbor.py))
- [`scripts/atif_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/atif_harbor.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/atif_harbor.py))
- [`scripts/atif_smoldataenvs.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/atif_smoldataenvs.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/atif_smoldataenvs.py))
- [`scripts/atif_traj2envs.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/atif_traj2envs.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/atif_traj2envs.py))
- [`scripts/eval_sweep.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/eval_sweep.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/eval_sweep.py))
- [`scripts/evaluate_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/evaluate_harbor.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/evaluate_harbor.py))
- [`scripts/launcher_eval.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/launcher_eval.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/launcher_eval.py))
- [`scripts/launcher_train.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/launcher_train.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/launcher_train.py))
- [`scripts/release_adapters.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/release_adapters.py) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/release_adapters.py))
- [`scripts/slurm_setup.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/scripts/slurm_setup.sh) ([Hub](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/scripts/slurm_setup.sh))
