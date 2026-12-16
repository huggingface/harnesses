#!/bin/bash
# Qwen4-35B-A3B harness adapters on HF Jobs: one h200x2 job per harness, each with one vLLM (GPU 0) serving the base and
# the adapter versions, and one LoRA AsyncGRPO trainer (GPU 1).
#
# The Qwen3.8-27B recipe's settings (safeagents, thinking off, one job per harness) on UltraTerminal, with what Qwen4
# needs, as the Inkling 2 Mini recipe does for Inkling:
#   - the job runs prepare_and_launch.py, which writes the serve copy (prepare_model.py: `qwen4_exp` config,
#     compatibility tokenizer, for vLLM and the trainer) and UltraTerminal's 1,726 trainable tasks (prepare_data.py) on
#     the job's disk, then runs launcher_train.py on them
#   - TRL at the head of huggingface/trl#8604, which tree-packs Qwen4-Exp (n-gram shift, PLE convolution and indexer
#     selection along each rollout's own path), built here into a wheel the job installs over the launcher's TRL; the
#     trainer gets transformers main (Qwen4 tree packing needs >=5.25)
#   - vLLM: the 46e324e5 nightly, which serves Qwen4Exp with runtime LoRA, in its own venv with transformers 5.24.1
#   - LoRA on the full-attention layers' q/k/v/o projections, and vLLM's adapter slots on those only
#     (--lora-target-modules): by default vLLM also holds a slot for every expert, which took it from about 70 to
#     156 GiB on a B300, more than an H200 has
#   - the trainer keeps the frozen 38 GiB n-gram embedding table in host memory (--ngram-on-cpu), as vLLM does: the
#     other 66 GiB of weights stay on the GPU
#   - a 32768-token window (TOKEN_BUDGET), as Inkling 2 Mini's on an H200 trainer; the B300 scripts used 65536
#   - 16 gradient-accumulation steps: a step is 16 tree-packed rows of up to TOKEN_BUDGET tokens, each holding whole
#     groups whose rollouts share their prefixes
#
#   BUCKET=<you>/<bucket> bash train_hf_jobs.sh                         pi, hermes and opencode, one job each
#   BUCKET=<you>/<bucket> HARNESSES=pi MAX_STEPS=2 N_TASKS=16 NUM_GENERATIONS=4 GRAD_ACCUM=2 MAX_INFLIGHT=8 \
#       bash train_hf_jobs.sh                                            smoke run (16 tasks: TRL stops after as many
#                                                                        all-equal-reward groups in a row as there are tasks)
#
#   HARNESSES     pi, hermes and/or opencode (default all three), one job each
#   THINKING      0 (default, the chat template's thinking off) or 1 (TOKEN_BUDGET / 2 output tokens a call)
#   N_TASKS       UltraTerminal tasks to train on, in prepare_data.py's interleaved order (default all 1726)
#   MIX_SPLIT     `REPO:N` of a Hub Harbor split mixed in, default none
#   TRAIN_EXTRA   more training-script options, e.g. "--resume-from-checkpoint /outputs/runs/<run>/checkpoint-N"
#
# Runs, logs and checkpoints go to the bucket: /outputs/runs/<run>/checkpoint-N (adapter only), /outputs/logs/<job>/.
# Submitting needs git, uv and the hf CLI, logged in with a token that can run Jobs; the job gets that token as HF_TOKEN,
# which the HF sandboxes the tasks run in also use.
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your user>/<bucket>, the bucket the job mounts on /outputs}"
HARNESSES="${HARNESSES:-pi hermes opencode}"
N_TASKS="${N_TASKS:-1726}"
MIX_SPLIT="${MIX_SPLIT:-}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
MAX_INFLIGHT="${MAX_INFLIGHT:-64}"
MAX_STALENESS="${MAX_STALENESS:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
TOKEN_BUDGET="${TOKEN_BUDGET:-32768}"
MAX_STEPS="${MAX_STEPS:-1000}"
LORA_R="${LORA_R:-32}"
LORA_TARGETS="${LORA_TARGETS:-q_proj,k_proj,v_proj,o_proj}"
THINKING="${THINKING:-0}"
TRAIN_EXTRA="${TRAIN_EXTRA:-}"
JOB_TIMEOUT="${JOB_TIMEOUT:-72h}"
MODEL_REVISION="${MODEL_REVISION:-849378c8db0d4537b7c6731738147378729d8920}"
TRANSFORMERS_COMMIT="${TRANSFORMERS_COMMIT:-58ce8a787d82f3713681921ccd7af29cf2c1d038}"
TRL_REF="${TRL_REF:-f749d9b7c31dad7254d8da1c2f7f0eed72625cc7}"  # the head of huggingface/trl#8604
VLLM_COMMIT="${VLLM_COMMIT:-46e324e5827bcdabe84275a6caef070ba1be84ad}"
if [ "$THINKING" = 1 ]; then
    CHAT_KWARGS='{"enable_thinking": true}'; MAX_OUTPUT_TOKENS=$((TOKEN_BUDGET / 2)); THINKING_ARGS=(--enable-thinking)
else
    CHAT_KWARGS='{"enable_thinking": false}'; MAX_OUTPUT_TOKENS=8192; THINKING_ARGS=(--no-responses-thinking)
fi
MIX_ARGS=()
[ -n "$MIX_SPLIT" ] && MIX_ARGS=(--mix-split "$MIX_SPLIT")
MAX_NUM_SEQS=$((2 * MAX_INFLIGHT))
MAX_LORAS=$((MAX_STALENESS + 2))
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
DEST="hf://buckets/$BUCKET/qwen4"

# TRL at the PR's head (fetched through the PR's ref: GitHub serves a PR's commits there), as a wheel the launcher
# installs over its own TRL (--trl-wheel)
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
git init -q "$WORK/trl"
git -C "$WORK/trl" fetch -q https://github.com/huggingface/trl "pull/8604/head"
git -C "$WORK/trl" checkout -q "$TRL_REF"
uv build -q --wheel --out-dir "$WORK/dist" "$WORK/trl"
WHEEL="$(basename "$WORK"/dist/trl-*.whl)"

# What the job reads from the bucket, mounted on /outputs: qwen4/ keeps this recipe's copies apart from other recipes'
hf buckets cp "$WORK/dist/$WHEEL" "$DEST/$WHEEL"
for f in "$SCRIPTS/launcher_train.py" "$SCRIPTS/atif_harbor.py" \
    "$HERE/prepare_model.py" "$HERE/prepare_data.py" "$HERE/async_grpo_harbor.py"; do
    hf buckets cp "$f" "$DEST/$(basename "$f")"
done

for HARNESS in $HARNESSES; do
    # triton 3.7.1: 3.6.0's gated-DeltaNet backward is wrong on Hopper (fla #640)
    hf jobs uv run --detach \
        --flavor h200x2 --image huggingface/trl --secrets HF_TOKEN --timeout "$JOB_TIMEOUT" \
        --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        --volume "hf://buckets/$BUCKET:/outputs" \
        "$HERE/prepare_and_launch.py" -- \
        --scripts /outputs/qwen4 --launcher train --revision "$MODEL_REVISION" \
        --data-root /outputs --trl-wheel "/outputs/qwen4/$WHEEL" --vllm-commit "$VLLM_COMMIT" \
        --pip-install "transformers@git+https://github.com/huggingface/transformers@$TRANSFORMERS_COMMIT triton==3.7.1 safeagents@git+https://github.com/huggingface/safeagents@5e683fa atif-scan==0.8.15 rich markdown-it-py mdurl pygments" \
        --harness "$HARNESS" --n-tasks "$N_TASKS" ${MIX_ARGS[@]+"${MIX_ARGS[@]}"} --interleave \
        --sandbox hf-sandbox --expose gradio \
        --vllm-device 0 --train-device 1 \
        --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len "$TOKEN_BUDGET" \
        --vllm-extra-args="--max-num-seqs $MAX_NUM_SEQS --lora-target-modules ${LORA_TARGETS//,/ } --default-chat-template-kwargs '$CHAT_KWARGS'" \
        --max-inflight "$MAX_INFLIGHT" --max-lora-rank "$LORA_R" --max-loras "$MAX_LORAS" \
        --max-output-tokens "$MAX_OUTPUT_TOKENS" "${THINKING_ARGS[@]}" \
        --ngram-on-cpu \
        --reward-key correctness,reward --num-generations "$NUM_GENERATIONS" \
        --gradient-accumulation-steps "$GRAD_ACCUM" --max-staleness "$MAX_STALENESS" --token-budget "$TOKEN_BUDGET" \
        --max-completion-length "$MAX_OUTPUT_TOKENS" --agent-step-limit 50 --agent-timeout 1800 --temperature 0.8 \
        --lora-r "$LORA_R" --lora-target-modules "$LORA_TARGETS" \
        --learning-rate "$LEARNING_RATE" --tool-efficiency-weight 0.1 \
        --safeagents --safeagents-plugin /outputs/qwen4/atif_harbor.py:checks \
        --max-steps "$MAX_STEPS" --save-steps 10 --save-total-limit 0 $TRAIN_EXTRA
done
