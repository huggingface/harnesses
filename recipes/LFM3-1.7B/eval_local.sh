#!/bin/bash
# Held-out pass@1 of LFM3-1.7B and its harness adapters on one local GPU. One vLLM serves the base and every
# checkpoint as an adapter, with one sandbox server per checkpoint. Results land in $DATA_ROOT/eval/<label>_<split>/.
#
# Same flags as eval_hf_jobs.sh, run here with `uv run`. Not run locally yet.
#
#   bash eval_local.sh                                                         the base model
#   CHECKPOINTS="LiquidAI/LFM3-1.7B@pi,hermes,opencode $PWD/outputs/runs/<run>/checkpoint-50@pi" bash eval_local.sh
#   SPLIT=traj2envs-heldout bash eval_local.sh
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-$PWD/outputs}"
SPLIT="${SPLIT:-final-heldout}"  # final-heldout | traj2envs-heldout
# <path|glob|hub id>@<harnesses>, space-separated
CHECKPOINTS="${CHECKPOINTS:-LiquidAI/LFM3-1.7B@pi,hermes,opencode}"
P=https://raw.githubusercontent.com/atmikshetty/vllm/5f67fbcbb2336b0e551c0df2b4c0eb51b030c553  # LFM3 vLLM model files
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}"
export JOB_ID="${JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}"

if [ "$SPLIT" = final-heldout ]; then
    SPLIT_ARGS=(--split FineEnvs/SmolDataEnvs-harbor-train --task-offset 1000 --difficulty easy,medium --n-tasks 150
        --docker-image docker.io/ybelkada/env-data-agent-train:opencode-1.19.5)
else
    SPLIT_ARGS=(--split harness-hub/traj2envs-rl@191a751bda511eada76f6a9a76513d143321a64a --task-offset 230 --n-tasks 40)
fi
read -r -a CHECKPOINT_LIST <<< "$CHECKPOINTS"

uv run "$SCRIPTS/launcher_eval.py" \
    --data-root "$DATA_ROOT" --eval-script-url "file://$SCRIPTS/evaluate_harbor.py" \
    --eval-lora --thinking --sandbox hf-sandbox --expose gradio \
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
