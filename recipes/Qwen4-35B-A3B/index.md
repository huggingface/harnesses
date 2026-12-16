---
id: harness-adapters/Qwen4-35B-A3B
title: Qwen4-35B-A3B harness adapters
type: recipe
project: harness-adapters
model_id: Qwen/Qwen4-35B-A3B
trainers:
- AsyncGRPOTrainer
platforms:
- hf_jobs
gpus:
- H200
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
- moe
date_added: '2026-12-04'
url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/index.html
markdown_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/index.md
json_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/recipe.json
yaml_url: https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/recipe.yaml
hub_tree: https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Qwen4-35B-A3B
released_collection: https://huggingface.co/collections/harness-hub/qwen4-35b-a3b-harness-adapters-6b16b6b92b3f8d00f457135a
---

# Qwen/Qwen4-35B-A3B — Harness adapters

LoRA adapters for agent harnesses on Qwen4-35B-A3B (qwen4_moe), trained with async GRPO. Released: Qwen4-35B-A3B-pi-adapted, a soup of steps 30 and 50 of a pi run at effort high (447 UltraTerminal hard tasks, gradient accumulation 64, a tool and length reward, TRL main with Qwen4 tree packing and sparse attention, 4 B300 GPUs), for every effort. The HF Jobs scripts run the earlier thinking-off setup on h200x2.

## Summary & Links

- **Recipe ID:** `harness-adapters/Qwen4-35B-A3B`
- **Model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Project:** [Harness adapters](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/index.md)
- **Trainers:** `AsyncGRPOTrainer`
- **Harnesses:** `pi`, `hermes`, `opencode`
- **GPUs:** H200
- **Platforms:** HF Jobs
- **Released models collection:** https://huggingface.co/collections/harness-hub/qwen4-35b-a3b-harness-adapters-6b16b6b92b3f8d00f457135a
- **Interactive command builder:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/index.html
- **Structured JSON:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/recipe.json
- **Recipe YAML:** https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/recipe.yaml
- **Space files:** https://huggingface.co/spaces/trl-lib/trl-recipes/tree/main/recipes/harness-adapters/Qwen4-35B-A3B

## Quickstart Commands

### Train on HF Jobs (not run as written yet · h200x2 per harness, 32768-token window (the earlier setup); evals on h200)

```bash
hf download trl-lib/trl-recipes --repo-type space --include "recipes/harness-adapters/*" --local-dir trl-recipes
cd trl-recipes/recipes/harness-adapters/Qwen4-35B-A3B
BUCKET="<your user>/<bucket>" bash train_hf_jobs.sh
```

### Evaluate on HF Jobs (not run as written yet · h200x2 per harness, 32768-token window (the earlier setup); evals on h200)

```bash
hf download trl-lib/trl-recipes --repo-type space --include "recipes/harness-adapters/*" --local-dir trl-recipes
cd trl-recipes/recipes/harness-adapters/Qwen4-35B-A3B
BENCH=tbfull \
POLICIES=base@pi,hermes,opencode \
BUCKET="<your user>/<bucket>" \
bash eval_hf_jobs.sh
```

## Guide

LoRA adapters for agent harnesses on [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`qwen4_moe`:
35B parameters, 3B active, gated DeltaNet + indexed attention, a per-layer n-gram embedding), trained with async GRPO.
Shared setup: [../README.md](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/README.md). Every setting: [recipe.yaml](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/recipe.yaml).

## Released adapter

| Harness | Adapter | What | Result (base → adapter, under pi) |
|---|---|---|---|
| pi | [Qwen4-35B-A3B-pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) | equal-weight soup of steps 30 and 50 of one run at effort `high`, for every effort (`low`, `high`, `xhigh`) | 0.87–0.98× the output tokens per solved attempt at every effort, on Terminal-Bench 2.1 and SWE-bench Pro (hard 51); accuracy within noise. Full results in the model card |

## Final setup (the released run)

The run trained on 4 B300 GPUs (vLLM on 2 with tensor parallelism, the trainer on 2), about 23 minutes per step.

| | |
|---|---|
| Tasks | 447 tasks of the `hard` subset of [UltraTerminal](https://huggingface.co/datasets/harness-hub/UltraTerminal), picked by the base model's solve rate at effort `high` (4 attempts each): all tasks solved sometimes, a third of the always-solved and a fifth of the never-solved, per pool |
| Harness | pi, reasoning effort `high` (thinking on), temperature 1.0 |
| Reward | verifier 0/1; on solved rollouts + 0.2 × clip(1 − tool calls / 30, 0, 1) − 0.2 × min(1, generated tokens / 16,384) |
| Rollouts | 8 per task, 192 in flight, at most 16 adapter versions stale |
| Window / output tokens per call | 65,536 / 32,768; 50 agent steps, 1,800 s per rollout |
| Batch | gradient accumulation 64: 64 tree-packed rows of up to 65,536 tokens a step (about 40–45 groups) |
| Learning rate | 2e-5, constant |
| LoRA | r 32, α 64, on `q/k/v/o_proj` of the 10 full-attention layers; experts, gated-DeltaNet layers and vision tower frozen |
| Steps | checkpoints every 10; the release averages steps 30 and 50 in ΔW space (`(α/r)·B·A`), truncated back to rank 32 by SVD |
| Model | the Hub checkpoint `849378c8`, served as is with `--tokenizer-mode hf` (vLLM's own Qwen4 tokenizer mode rejects its chat requests) |
| TRL | main, with tree packing for Qwen4 ([#8604](https://github.com/huggingface/trl/pull/8604)) and its Triton sparse attention for the indexed layers ([#8837](https://github.com/huggingface/trl/pull/8837)); both now merged: main at `7681bb5a` or later (the run used main `6446a536` with #8837 before its merge) |
| Transformers / vLLM | main `4f428dd6` / nightly `486a9b17` (0.35.0rc1.dev384), tool parser `qwen3_xml`, reasoning parser `qwen3` |
| vLLM flags | `--tokenizer-mode hf --kernel-config.enable_flashinfer_autotune=false --disable-custom-all-reduce`; the trainer runs with `USE_HUB_KERNELS=NO` |

What mattered:
- **Gradient accumulation 64.** The same run at 16 (about 10 groups a step) stayed within noise of the base at step 50;
  the release comes from the run at 64.
- **Task selection.** Of the 1,103 tasks, the base never solved 425 and always solved 343 in 4 attempts: groups of 8
  with no advantage. On the kept 447, about 40% of groups are predicted to have none.
- **The soup.** Single checkpoints traded accuracy for tokens from one step to the next and helped at one effort
  more than another; the average of steps 30 and 50 saved tokens at all three.
- **vLLM cold start.** FlashInfer's MoE autotuning re-runs per layer and pushed the first start past 20 minutes:
  turn it off, or raise `VLLM_READY_TIMEOUT_S` (the run used 2,700 s).

## HF Jobs scripts (earlier setup, not the released run)

`train_hf_jobs.sh` and `eval_hf_jobs.sh` run the earlier version of this recipe on h200x2: thinking off,
temperature 0.8, a 32,768-token window, gradient accumulation 16, UltraTerminal's 1,726 trainable rows, TRL #8604's
head as a wheel, and a `qwen4_exp` serve copy for an older vLLM nightly. **Not run on GPUs.** The released setup does
not fit HF Jobs: at a 65,536-token window the trainer took about 174 GiB, more than an H200 has.

```sh
BUCKET=<you>/<bucket> HARNESSES=pi MAX_STEPS=2 N_TASKS=16 NUM_GENERATIONS=4 GRAD_ACCUM=2 MAX_INFLIGHT=8 bash train_hf_jobs.sh
BUCKET=<you>/<bucket> bash train_hf_jobs.sh
BUCKET=<you>/<bucket> BENCH=tbfull POLICIES="/outputs/runs/<run>/checkpoint-50@pi" bash eval_hf_jobs.sh
```

| Variable | Pick | Default |
|---|---|---|
| `HARNESSES` | `pi`, `hermes`, `opencode`, one h200x2 job each | all three |
| `THINKING` | `0` (off) or `1` (half the window as output per call; not run) | `0` |
| `N_TASKS` | UltraTerminal rows, pools interleaved | 1,726 |
| `GRAD_ACCUM`, `TOKEN_BUDGET`, `MAX_STEPS` | batch, window, length | 16, 32,768, 1,000 |
| `BENCH` (eval) | `tbfull`, `sbp` (needs `harness-hub` read access), `tb` (18 tasks) | `tbfull` |

What the scripts do for Qwen4:
- **Prepare on the job.** [prepare_and_launch.py](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/prepare_and_launch.py) downloads the checkpoint, writes the serve
  copy ([prepare_model.py](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/prepare_model.py): `qwen4_moe` renamed `qwen4_exp`, the checkpoint's `tokenizer-compat/`
  as tokenizer) and the tasks ([prepare_data.py](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/prepare_data.py): pinned archives, SHA-256 checked, cyber images
  shortened to Docker Hub's same digest), then runs the launcher.
- **n-gram table on the CPU.** `--ngram-on-cpu` keeps the frozen 38 GiB n-gram embedding in host memory, as vLLM does.
- **vLLM adapter slots on attention only.** `--lora-target-modules q_proj k_proj v_proj o_proj`: by default vLLM holds
  a slot for every expert (156 GiB instead of about 70).
- **Training script.** [async_grpo_harbor.py](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/async_grpo_harbor.py), TRL main's harness trainer, adds
  `--enable-thinking` and `--ngram-on-cpu`.

## Known limitations

- The checkpoint's 31 multi-token-prediction tensors are not loaded by the trainer.
- Qwen4 has no sequence-classification mapping, so RewardTrainer cannot load it the standard way.
- The 447-task list is not published: it comes from a per-task difficulty sweep of the base model, reproducible with
  the selection rule above.

## Hyperparameters

| Parameter | Value |
|---|---|
| `harness` | `pi` |
| `hardware` | `4 B300 GPUs: vLLM on 2 (tensor parallel), the trainer on 2; ~23 min per step` |
| `reasoning_effort` | `high` |
| `temperature` | `1` |
| `lora_r` | `32` |
| `lora_alpha` | `64` |
| `lora_target_modules` | `q_proj, k_proj, v_proj, o_proj` |
| `learning_rate` | `2e-5` |
| `num_generations` | `8` |
| `gradient_accumulation_steps` | `64` |
| `max_staleness` | `16` |
| `max_inflight` | `192` |
| `max_completion_length` | `32,768` |
| `max_model_len` | `65,536` |
| `token_budget` | `65,536` |
| `agent_step_limit` | `50` |
| `agent_timeout_s` | `1,800` |
| `verifier_timeout_s` | `300` |
| `reward` | `verifier 0/1; on solved rollouts + 0.2 x clip(1 - tool calls / 30, 0, 1) - 0.2 x min(1, generated tokens / 16384)` |
| `save_steps` | `10` |
| `release` | `0.5 x step 30 + 0.5 x step 50, averaged in delta-W space ((alpha/r) B A), truncated SVD back to rank 32` |
| `tree_packing` | `true` |

### Serving (vLLM)

| Setting | Value |
|---|---|
| `released_run` | `nightly 486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e (0.35.0rc1.dev384)` |
| `released_run_args` | `--tokenizer-mode hf, --kernel-config.enable_flashinfer_autotune=false, --disable-custom-all-reduce, --enable-prefix-caching, --default-chat-template-kwargs '{"enable_thinking": true, "reasoning_effort": "high"}'` |
| `hf_jobs_wheel` | `46e324e5827bcdabe84275a6caef070ba1be84ad (0.34.1rc1.dev212): Qwen4ExpForConditionalGeneration with runtime LoRA` |
| `hf_jobs_args` | `--lora-target-modules q_proj k_proj v_proj o_proj, --default-chat-template-kwargs '{"enable_thinking": false}'` |
| `tool_call_parser` | `qwen3_xml` |
| `reasoning_parser` | `qwen3` |

### Hardware

- **HF Jobs:** h200x2 per harness, 32768-token window (the earlier setup); evals on h200 (untested)

## Datasets

### Training

- [`harness-hub/UltraTerminal (released run): 447 tasks of its hard subset, kept by the base model's solve rate at effort high (4 attempts): tasks solved sometimes, a third of the always-solved and a fifth of the never-solved, per pool`](https://huggingface.co/datasets/harness-hub/UltraTerminal)
- [`harness-hub/UltraTerminal@59c283d557bf0605bb345cef6d5521bc93948484 (HF Jobs scripts): the 1,726 rows the inventory does not exclude from training (1,000 cyber_authorization, 502 knowledge_work, 210 business_automation, 14 coding_additions), as Harbor task folders written on the job by prepare_data.py, pools interleaved`](https://huggingface.co/datasets/harness-hub/UltraTerminal)

### Evaluation

| Benchmark | Details |
|---|---|
| `tbfull` | harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb, all 89 tasks, 3600 s and 100 steps |
| `tb` | harborframework/terminal-bench-2.1@3e235dff6880252a587fa479c09bcb1e16edf2eb, 18 tasks (20%), 3600 s and 100 steps |
| `sbp` | harness-hub/swebench-pro-v2-hard51-harbor, 7200 s and 100 steps |

## TRL Version

Runs on `huggingface/trl` main at [`7681bb5a`](https://github.com/huggingface/trl/commit/7681bb5a125ba621c71dcf8b6811631226270705) (PR [#8837](https://github.com/huggingface/trl/pull/8837)).

```bash
pip install "trl @ git+https://github.com/huggingface/trl.git@7681bb5a125ba621c71dcf8b6811631226270705"
```

## Files

- [`train_hf_jobs.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/train_hf_jobs.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Qwen4-35B-A3B/train_hf_jobs.sh))
- [`eval_hf_jobs.sh`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/eval_hf_jobs.sh) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Qwen4-35B-A3B/eval_hf_jobs.sh))
- [`recipe.yaml`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/recipe.yaml) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Qwen4-35B-A3B/recipe.yaml))
- [`async_grpo_harbor.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/async_grpo_harbor.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Qwen4-35B-A3B/async_grpo_harbor.py))
- [`prepare_and_launch.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/prepare_and_launch.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Qwen4-35B-A3B/prepare_and_launch.py))
- [`prepare_data.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/prepare_data.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Qwen4-35B-A3B/prepare_data.py))
- [`prepare_model.py`](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Qwen4-35B-A3B/prepare_model.py) ([Hub raw](https://huggingface.co/spaces/trl-lib/trl-recipes/raw/main/recipes/harness-adapters/Qwen4-35B-A3B/prepare_model.py))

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
