#!/bin/bash
# LFM3-1.7B harness adapters on one local machine with 2 GPUs:
# vLLM on GPU 0, the three trainers sharing GPU 1. The released run used H200s (141 GB).
#
# Same launcher and training flags as train_hf_jobs.sh, run here with `uv run` instead of on HF Jobs. Not run locally
# yet. Needs uv, 2 GPUs and HF_TOKEN (also what the HF sandboxes run under). Runs are written to $DATA_ROOT/runs/.
#
#   bash train_local.sh
#   MAX_STEPS=2 bash train_local.sh                   short smoke run
set -euo pipefail

MAX_STEPS="${MAX_STEPS:-400}"
DATA_ROOT="${DATA_ROOT:-$PWD/outputs}"
TRL_WHEEL="${TRL_WHEEL:-}"
REV=191a751bda511eada76f6a9a76513d143321a64a  # harness-hub/traj2envs-rl revision the adapters were trained on
P=https://raw.githubusercontent.com/atmikshetty/vllm/5f67fbcbb2336b0e551c0df2b4c0eb51b030c553  # LFM3 vLLM model files
HERE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$HERE/../scripts"
export HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}"
# Names this run's folders (logs/<id>, runs/<model>-<harness>-<id>-...), as HF_JOB_ID does on HF Jobs
export JOB_ID="${JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRL_ARGS=()
if [ -n "$TRL_WHEEL" ]; then TRL_ARGS=(--trl-wheel "$TRL_WHEEL"); fi

uv run "$SCRIPTS/launcher_train.py" \
    --data-root "$DATA_ROOT" ${TRL_ARGS[@]+"${TRL_ARGS[@]}"} \
    --train-script-url "file://$SCRIPTS/async_grpo_harbor.py" --expose gradio \
    --pip-install "safeagents@git+https://github.com/huggingface/safeagents@5e683fa atif-scan==0.8.15 rich markdown-it-py mdurl pygments" \
    --model LiquidAI/LFM3-1.7B --trust-remote-code \
    --vllm-commit fac2ce2eb3633c44a104a66dbb30d0e6c7f4493e \
    --vllm-overlay "$P/vllm/model_executor/models/lfm3.py" \
    --vllm-overlay "$P/vllm/model_executor/models/registry.py" \
    --vllm-overlay "$P/vllm/model_executor/layers/mamba/ops/causal_conv1d.py" \
    --vllm-extra-args=--trust-remote-code \
    --tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len 131072 \
    --run pi:pi:medium:300,hard:250 \
    --run hermes:hermes:medium:300,hard:250 \
    --run opencode:opencode:medium:300,hard:250 \
    --split FineEnvs/SmolDataEnvs-harbor-train --n-tasks 550 \
    --mix-split "harness-hub/traj2envs-rl@$REV:230" --max-output-tokens 32768 \
    --sandbox hf-sandbox --docker-image docker.io/ybelkada/env-data-agent-train:opencode-1.19.5 \
    --vllm-device 0 --train-device 1,1,1 \
    --max-inflight 48 --max-lora-rank 32 --max-loras 18 \
    --reward-key correctness,reward --num-generations 8 --gradient-accumulation-steps 4 --max-staleness 4 \
    --max-completion-length 16384 --agent-step-limit 17 --agent-timeout 600 --temperature 0.8 \
    --lora-r 32 --lora-target-modules all-linear --learning-rate 1e-5 --tool-efficiency-weight 0.1 \
    --token-budget 65536 \
    --safeagents --safeagents-plugin "$SCRIPTS/atif_smoldataenvs.py:checks" --safeagents-plugin "$SCRIPTS/atif_traj2envs.py:checks" \
    --max-steps "$MAX_STEPS" --save-steps 10 --save-total-limit 0
