#!/bin/bash
# Held-out pass@1 of LFM3-1.7B and its harness adapters on HF Jobs (1x H200). One vLLM serves the base and every
# checkpoint as an adapter, with one sandbox server per checkpoint, all evaluated at once. Results land in
# /outputs/eval/<label>_<split>/summary.json on the bucket.
#
# Same flags as the scheduled sweep that evaluated the released run (../scripts/eval_sweep.py).
#
#   bash eval_hf_jobs.sh                                      base + the released checkpoints, on SmolDataEnvs held-out
#   SPLIT=traj2envs-heldout bash eval_hf_jobs.sh              the traj2envs held-out tasks instead
#   CHECKPOINTS="/outputs/runs/<run>/checkpoint-50@pi" bash eval_hf_jobs.sh
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET=<your user>/<bucket>, the bucket the job mounts on /outputs}"
SPLIT="${SPLIT:-final-heldout}"  # final-heldout | traj2envs-heldout
JOB=6aedb4820e0338d1bb8107eb     # the released training job, whose runs are under /outputs/runs
# <path|glob|hub id>@<harnesses>, space-separated
CHECKPOINTS="${CHECKPOINTS:-LiquidAI/LFM3-1.7B@pi,hermes,opencode \
/outputs/runs/LFM3-1.7B-pi-$JOB-*/checkpoint-400@pi \
/outputs/runs/LFM3-1.7B-hermes-$JOB-*/checkpoint-400@hermes \
/outputs/runs/LFM3-1.7B-opencode-$JOB-*/checkpoint-400@opencode}"
P=https://raw.githubusercontent.com/atmikshetty/vllm/5f67fbcbb2336b0e551c0df2b4c0eb51b030c553  # LFM3 vLLM model files
SCRIPTS="$(cd "$(dirname "$0")/../scripts" && pwd)"

if [ "$SPLIT" = final-heldout ]; then
    SPLIT_ARGS=(--split FineEnvs/SmolDataEnvs-harbor-train --task-offset 1000 --difficulty easy,medium --n-tasks 150
        --docker-image docker.io/ybelkada/env-data-agent-train:opencode-1.19.5)
else
    SPLIT_ARGS=(--split harness-hub/traj2envs-rl@191a751bda511eada76f6a9a76513d143321a64a --task-offset 230 --n-tasks 40)
fi
read -r -a CHECKPOINT_LIST <<< "$CHECKPOINTS"

# The job reads the eval client from the bucket, mounted on /outputs
hf buckets cp "$SCRIPTS/evaluate_harbor.py" "hf://buckets/$BUCKET/evaluate_harbor.py"

hf jobs uv run --detach \
    --flavor h200 --image huggingface/trl --secrets HF_TOKEN --timeout 6h \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$SCRIPTS/launcher_eval.py" -- \
    --data-root /outputs --eval-lora --thinking --sandbox hf-sandbox --expose gradio \
    --model LiquidAI/LFM3-1.7B --max-model-len 131072 --eval-tag "$SPLIT" \
    --eval-harnesses pi,hermes,opencode \
    --eval-checkpoints "${CHECKPOINT_LIST[@]}" \
    --vllm-commit fac2ce2eb3633c44a104a66dbb30d0e6c7f4493e \
    --vllm-overlay "$P/vllm/model_executor/models/lfm3.py" \
    --vllm-overlay "$P/vllm/model_executor/models/registry.py" \
    --vllm-overlay "$P/vllm/model_executor/layers/mamba/ops/causal_conv1d.py" \
    --vllm-extra-args=--trust-remote-code \
    --tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-inflight 32 \
    "${SPLIT_ARGS[@]}"
