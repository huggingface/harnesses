#!/bin/bash -l
# Qwen3.8-Flash-Next harness adapter on one 8-GPU node (B300, 288 GB each): vLLM tensor + expert parallel on
# VLLM_DEVICES, the LoRA AsyncGRPO trainer sharded with FSDP2 over TRAIN_DEVICE (one process per GPU).
#
# The trainer keeps its log-probs within 0.06 of vLLM's: FSDP2 instead of a device_map split, the n-gram table on CPU
# and the token embedding replicated outside FSDP, and tree packing through three module-level functions of a patched
# modeling file. In front of the launcher's venv on PYTHONPATH:
#   - TRL_SRC: upstream TRL at d115286b with trl.patch applied (AsyncGRPO + Qwen4-Exp tree packing)
#   - OVERLAY: transformers' modeling_qwen4_exp.py replaced by modeling_qwen4_exp.flashnext.py (see the README)
# vLLM runs from its own venv (VLLM_VENV) through a wrapper that keeps the trainer's PYTHONPATH away from it. The
# launcher is scripts/launcher_train_fsdp.py, written once by make_launcher_fsdp.py.
#
# Node layout: vLLM on GPUs 4-7, FSDP over 0-3 (266 of 268 GiB per trainer GPU measured), 4 micro-batches of 64k tokens
# per rank, i.e. 16 rows per step.
#
#   MAX_STEPS=3 sbatch --time=3:00:00 -p <partition> train_slurm.sh       smoke run: check the log-prob gap
#   sbatch -p <partition> train_slurm.sh
#SBATCH --job-name=ha-flashnext
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

ROOT="${ROOT:-$HOME/harness-adapters}"
HARNESS="${HARNESS:-pi}"
SPLIT="${SPLIT:-harness-hub/scale800-harbor@56c7f75d01f70859ec1354e97866e32a175c1a40}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
MAX_INFLIGHT="${MAX_INFLIGHT:-64}"
MAX_STALENESS="${MAX_STALENESS:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"  # per rank: a step trains on GRAD_ACCUM x trainer GPUs rows
TOKEN_BUDGET="${TOKEN_BUDGET:-65536}"
MAX_STEPS="${MAX_STEPS:-1000}"
TRAIN_EXTRA="${TRAIN_EXTRA:-}"
VLLM_DEVICES="${VLLM_DEVICES:-4,5,6,7}"
TRAIN_DEVICE="${TRAIN_DEVICE:-0,1,2,3}"
# THINKING=1 (default): the chat template's thinking on
THINKING="${THINKING:-1}"
if [ "$THINKING" = 1 ]; then
    CHAT_KWARGS='{"enable_thinking": true}'; MAX_OUTPUT_TOKENS=$((TOKEN_BUDGET / 2)); THINKING_ARGS=()
else
    CHAT_KWARGS='{"enable_thinking": false}'; MAX_OUTPUT_TOKENS=8192; THINKING_ARGS=(--no-responses-thinking)
fi
TRL_SRC="${TRL_SRC:-$ROOT/trl}"
OVERLAY="${OVERLAY:-$ROOT/overlay-flashnext}"
VLLM_VENV="${VLLM_VENV:-$ROOT/venv-vllm}"
MAX_NUM_SEQS=$((2 * MAX_INFLIGHT))
MAX_LORAS=$((MAX_STALENESS + 2))
TP=$(echo "$VLLM_DEVICES" | tr ',' '\n' | wc -l)
source "$ROOT/scripts/slurm_setup.sh"

export PYTHONPATH="$TRL_SRC:$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
export OPENENV_MAX_MODEL_LEN="$TOKEN_BUDGET"  # the capture proxy stops a rollout that would not fit
export VLLM_ALLREDUCE_USE_FLASHINFER=0  # FlashInfer's MNNVL all-reduce crashed at TP > 1 on B300
mkdir -p vllm-bin
printf '#!/bin/bash\nunset PYTHONPATH\nexec %s "$@"\n' "$VLLM_VENV/bin/vllm" > vllm-bin/vllm
chmod +x vllm-bin/vllm
export PATH="$PWD/vllm-bin:$PATH"
python -c "
import trl, transformers, transformers.models.qwen4_exp.modeling_qwen4_exp as m
print('trl', trl.__file__, '| transformers', transformers.__file__, '| tree functions', all(hasattr(m, f) for f in ('qsa_select_tokens', 'ngram_shift_right', 'ple_short_conv')))
"

python "$ROOT/scripts/launcher_train_fsdp.py" \
    --data-root "$ROOT/data" \
    --train-script-url "file://$ROOT/Qwen3.8-Flash-Next/async_grpo_harbor.py" \
    --model Qwen/Qwen3.8-Flash-Next --harness "$HARNESS" --split "$SPLIT" --n-tasks 1000 \
    --mix-split harness-hub/termgrade-train-harbor:300 --interleave \
    --sandbox hf-sandbox --expose "${EXPOSE:-cloudflare}" \
    --vllm-port "$VLLM_PORT" --server-port "$SERVER_PORT" --capture-port "$CAPTURE_PORT" \
    --vllm-device "$VLLM_DEVICES" --train-device "$TRAIN_DEVICE" \
    --tool-call-parser qwen3_coder --reasoning-parser qwen3 --max-model-len "$TOKEN_BUDGET" \
    --vllm-extra-args="--language-model-only --enable-prefix-caching --mamba-cache-mode align --max-num-seqs $MAX_NUM_SEQS --tensor-parallel-size $TP --enable-expert-parallel --disable-custom-all-reduce --model-loader-extra-config '{\"enable_weights_track\": false}' --default-chat-template-kwargs '$CHAT_KWARGS'" \
    --max-inflight "$MAX_INFLIGHT" --max-lora-rank 32 --max-loras "$MAX_LORAS" \
    "${THINKING_ARGS[@]}" --max-output-tokens "$MAX_OUTPUT_TOKENS" \
    --reward-key correctness,reward --num-generations 8 \
    --gradient-accumulation-steps "$GRAD_ACCUM" --max-staleness "$MAX_STALENESS" --token-budget "$TOKEN_BUDGET" \
    --max-completion-length "$MAX_OUTPUT_TOKENS" --agent-step-limit 50 --agent-timeout 1800 --temperature 0.8 \
    --lora-r 32 --lora-target-modules q_proj,k_proj,v_proj,o_proj \
    --learning-rate "$LEARNING_RATE" --tool-efficiency-weight 0.1 \
    --safeagents --safeagents-plugin "$ROOT/scripts/atif_harbor.py:checks" \
    --max-steps "$MAX_STEPS" --save-steps 5 --save-total-limit 0 $TRAIN_EXTRA
