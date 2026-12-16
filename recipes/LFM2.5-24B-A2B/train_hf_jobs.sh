#!/bin/bash
# LFM2.5-24B-A2B harness adapters on HF Jobs: one vLLM (GPU 0) serving the base and every adapter version, and one LoRA
# AsyncGRPO trainer per harness (pi, hermes, opencode on GPUs 1, 2, 3), on 4x H200.
#
# This is the command of the released run (HF job 6aedb47a0e0338d1bb8107e8, 2026-11-06), with the bucket as a variable.
#
#   bash train_hf_jobs.sh
#   BUCKET=<user>/<bucket> MAX_STEPS=2 bash train_hf_jobs.sh          short smoke run
#   TRL_WHEEL=/outputs/wheels/trl-....whl bash train_hf_jobs.sh       a TRL wheel already on the bucket, over the
#                                                                     launcher's pinned TRL
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your user>/<bucket>, the bucket the job mounts on /outputs}"
MAX_STEPS="${MAX_STEPS:-200}"
TRL_WHEEL="${TRL_WHEEL:-}"
REV=191a751bda511eada76f6a9a76513d143321a64a  # harness-hub/traj2envs-rl revision the adapters were trained on
SCRIPTS="$(cd "$(dirname "$0")/../scripts" && pwd)"

# The job reads the training script and the safeagents plugins from the bucket, mounted on /outputs
for f in async_grpo_harbor.py atif_smoldataenvs.py atif_traj2envs.py; do
    hf buckets cp "$SCRIPTS/$f" "hf://buckets/$BUCKET/$f"
done

TRL_ARGS=()
if [ -n "$TRL_WHEEL" ]; then TRL_ARGS=(--trl-wheel "$TRL_WHEEL"); fi

hf jobs uv run --detach \
    --flavor h200x4 --image huggingface/trl --secrets HF_TOKEN --timeout 36h \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$SCRIPTS/launcher_train.py" -- \
    --data-root /outputs ${TRL_ARGS[@]+"${TRL_ARGS[@]}"} \
    --pip-install "safeagents@git+https://github.com/huggingface/safeagents@5e683fa atif-scan==0.8.15 rich markdown-it-py mdurl pygments" \
    --model LiquidAI/LFM2.5-24B-A2B \
    --tool-call-parser lfm2 --reasoning-parser qwen3 --max-model-len 131072 \
    --run pi:pi:medium:100,hard:200 \
    --run hermes:hermes:medium:100,hard:200 \
    --run opencode:opencode:medium:100,hard:200 \
    --split FineEnvs/SmolDataEnvs-harbor-train --n-tasks 300 \
    --mix-split "harness-hub/traj2envs-rl@$REV:230" --max-output-tokens 32768 \
    --sandbox hf-sandbox --docker-image docker.io/ybelkada/env-data-agent-train:opencode-1.19.5 \
    --vllm-device 0 --train-device 1,2,3 \
    --max-inflight 48 --max-lora-rank 32 --max-loras 18 \
    --reward-key correctness,reward --num-generations 8 --gradient-accumulation-steps 4 --max-staleness 4 \
    --max-completion-length 16384 --agent-step-limit 17 --agent-timeout 600 --temperature 0.8 \
    --lora-r 32 --lora-target-modules all-linear --learning-rate 1e-5 --tool-efficiency-weight 0.1 \
    --safeagents --safeagents-plugin /outputs/atif_smoldataenvs.py:checks --safeagents-plugin /outputs/atif_traj2envs.py:checks \
    --max-steps "$MAX_STEPS" --save-steps 10 --save-total-limit 0
