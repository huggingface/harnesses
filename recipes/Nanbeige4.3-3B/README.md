# Nanbeige4.3-3B harness adapter for pi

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

The original schedule had 2,048 entries across five domains. The [downloadable list](train_tasks.txt)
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

Each HF Sandbox needs network access to reach the model. [prepare_data.py](prepare_data.py) adapts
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

- **Preserve previous turns.** [prepare_model.py](prepare_model.py) keeps whitespace around reasoning and
  tool calls intact. With `enable_thinking` and `preserve_thinking` on, pi sends the same token prefix back
  after each tool result. Training disables automatic context compaction.
- **Keep the KV cache in BF16.** Uncalibrated FP8 caused repetition on the first turn. Use
  `--kv-cache-dtype auto` with BF16 weights and the `qwen3` and `qwen3_coder` parsers.
- **Account for the two loops.** Nanbeige runs each decoder layer twice. The trainer uses a static DDP
  graph and passes the tree attention indices through both loops during gradient checkpointing.

See the [shared setup](../README.md) and [recipe.yaml](recipe.yaml) for all settings and version pins.
