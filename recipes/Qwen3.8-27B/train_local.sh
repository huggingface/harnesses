#!/bin/bash
# Qwen3.8-27B harness adapter for one harness on one local machine with 2 GPUs: one vLLM (GPU 0) serving the base and
# the adapter versions, and one LoRA AsyncGRPO trainer (GPU 1). The 27B trainer needs ~140 GB: H200 or B200 class.
#
# The settings of the final runs, with the HF Jobs install (train_hf_jobs.sh): TRL from the async-grpo-shared-vllm
# commit and Triton 3.7.1, run here with `uv run`. Not run locally yet. Runs are written to $DATA_ROOT/runs/.
#
#   HARNESS=pi bash train_local.sh
#   HARNESS=pi MAX_STEPS=5 MAX_INFLIGHT=16 bash train_local.sh            short smoke run
set -euo pipefail

HARNESS="${HARNESS:?HARNESS=pi, hermes or opencode}"
DATA_ROOT="${DATA_ROOT:-$PWD/outputs}"
SPLIT="${SPLIT:-harness-hub/scale800-harbor@56c7f75d01f70859ec1354e97866e32a175c1a40}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
MAX_INFLIGHT="${MAX_INFLIGHT:-64}"
MAX_STALENESS="${MAX_STALENESS:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
TOKEN_BUDGET="${TOKEN_BUDGET:-65536}"  # the 27B trainer peaked at 138 GiB of 141 on an H200 with this
MAX_STEPS="${MAX_STEPS:-1000}"
MAX_NUM_SEQS=$((2 * MAX_INFLIGHT))
MAX_LORAS=$((MAX_STALENESS + 2))
# HarnessAsyncGRPOTrainer, which this training script uses, is on the async-grpo-shared-vllm branch, not in the
# launcher's pinned TRL
TRL="${TRL:-trl @ git+https://github.com/younesbelkada/trl.git@e498acc637084cffff14deb09ccdc423a766adb2}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}"  # also what the HF sandboxes run under
# Names this run's folders (logs/<id>, runs/<model>-<harness>-<id>-...), as HF_JOB_ID does on HF Jobs
export JOB_ID="${JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# triton 3.7.1: 3.6.0's gated-DeltaNet backward is wrong on Hopper (fla #640)
uv run "$SCRIPTS/launcher_train.py" \
    --data-root "$DATA_ROOT" --trl-wheel "$TRL" \
    --pip-install "triton==3.7.1 safeagents@git+https://github.com/huggingface/safeagents@5e683fa atif-scan==0.8.15 rich markdown-it-py mdurl pygments" \
    --train-script-url "file://$HERE/async_grpo_harbor.py" \
    --model Qwen/Qwen3.8-27B --harness "$HARNESS" --split "$SPLIT" --n-tasks 1000 \
    --mix-split harness-hub/termgrade-train-harbor:300 --interleave \
    --sandbox hf-sandbox --expose gradio \
    --vllm-device 0 --train-device 1 \
    --tool-call-parser qwen3_xml --reasoning-parser qwen3 --max-model-len "$TOKEN_BUDGET" \
    --vllm-extra-args="--language-model-only --enable-prefix-caching --mamba-cache-mode align --max-num-seqs $MAX_NUM_SEQS --default-chat-template-kwargs '{\"enable_thinking\": false}'" \
    --max-inflight "$MAX_INFLIGHT" --max-lora-rank 32 --max-loras "$MAX_LORAS" \
    --no-responses-thinking \
    --reward-key correctness,reward --num-generations 8 \
    --gradient-accumulation-steps "$GRAD_ACCUM" --max-staleness "$MAX_STALENESS" --token-budget "$TOKEN_BUDGET" \
    --max-completion-length 16384 --agent-step-limit 50 --agent-timeout 1800 --temperature 0.8 \
    --lora-r 32 --lora-target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --learning-rate "$LEARNING_RATE" --tool-efficiency-weight 0.1 \
    --safeagents --safeagents-plugin "$SCRIPTS/atif_harbor.py:checks" \
    --max-steps "$MAX_STEPS" --save-steps 10 --save-total-limit 0
