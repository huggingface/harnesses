#!/bin/bash
# Held-out pass@1 of TwIL-8B and its harness adapters on HF Jobs (1x H200). One vLLM serves the base and every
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
JOB=6aedb49dc78863f9c63408be     # the released training job, whose runs are under /outputs/runs
# <path|glob|hub id>@<harnesses>, space-separated
CHECKPOINTS="${CHECKPOINTS:-webAI-Official/TwIL-8B@pi,hermes,opencode \
/outputs/runs/TwIL-8B-pi-$JOB-*/checkpoint-90@pi \
/outputs/runs/TwIL-8B-hermes-$JOB-*/checkpoint-60@hermes \
/outputs/runs/TwIL-8B-opencode-$JOB-*/checkpoint-100@opencode}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"

if [ "$SPLIT" = final-heldout ]; then
    SPLIT_ARGS=(--split FineEnvs/SmolDataEnvs-harbor-train --task-offset 1000 --difficulty easy,medium --n-tasks 150
        --docker-image docker.io/ybelkada/env-data-agent-train:opencode-1.19.5)
else
    SPLIT_ARGS=(--split harness-hub/traj2envs-rl@191a751bda511eada76f6a9a76513d143321a64a --task-offset 230 --n-tasks 40)
fi
read -r -a CHECKPOINT_LIST <<< "$CHECKPOINTS"

# The job reads the eval client and the chat template from the bucket, mounted on /outputs
hf buckets cp "$SCRIPTS/evaluate_harbor.py" "hf://buckets/$BUCKET/evaluate_harbor.py"
hf buckets cp "$HERE/chat_template.jinja" "hf://buckets/$BUCKET/twil_chat_template.jinja"

hf jobs uv run --detach \
    --flavor h200 --image huggingface/trl --secrets HF_TOKEN --timeout 6h \
    --volume "hf://buckets/$BUCKET:/outputs" \
    "$SCRIPTS/launcher_eval.py" -- \
    --data-root /outputs --eval-lora --thinking --sandbox hf-sandbox --expose gradio \
    --model webAI-Official/TwIL-8B --max-model-len 131072 --eval-tag "$SPLIT" \
    --eval-harnesses pi,hermes,opencode \
    --eval-checkpoints "${CHECKPOINT_LIST[@]}" \
    --vllm-extra-args="--chat-template /outputs/twil_chat_template.jinja" \
    --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --max-output-tokens 32768 --max-inflight 24 --agent-step-limit 30 --agent-timeout 1200 \
    "${SPLIT_ARGS[@]}"
