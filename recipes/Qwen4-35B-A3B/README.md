# Qwen4-35B-A3B harness adapters

LoRA adapters for agent harnesses on [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`qwen4_moe`:
35B parameters, 3B active, gated DeltaNet + indexed attention, a per-layer n-gram embedding), trained with async GRPO.
Shared setup: [../README.md](../README.md). Every setting: [recipe.yaml](recipe.yaml).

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
- **Prepare on the job.** [prepare_and_launch.py](prepare_and_launch.py) downloads the checkpoint, writes the serve
  copy ([prepare_model.py](prepare_model.py): `qwen4_moe` renamed `qwen4_exp`, the checkpoint's `tokenizer-compat/`
  as tokenizer) and the tasks ([prepare_data.py](prepare_data.py): pinned archives, SHA-256 checked, cyber images
  shortened to Docker Hub's same digest), then runs the launcher.
- **n-gram table on the CPU.** `--ngram-on-cpu` keeps the frozen 38 GiB n-gram embedding in host memory, as vLLM does.
- **vLLM adapter slots on attention only.** `--lora-target-modules q_proj k_proj v_proj o_proj`: by default vLLM holds
  a slot for every expert (156 GiB instead of about 70).
- **Training script.** [async_grpo_harbor.py](async_grpo_harbor.py), TRL main's harness trainer, adds
  `--enable-thinking` and `--ngram-on-cpu`.

## Known limitations

- The checkpoint's 31 multi-token-prediction tensors are not loaded by the trainer.
- Qwen4 has no sequence-classification mapping, so RewardTrainer cannot load it the standard way.
- The 447-task list is not published: it comes from a per-task difficulty sweep of the base model, reproducible with
  the selection rule above.
