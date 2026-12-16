# LFM3-1.7B harness adapters

LoRA adapters for pi, hermes and opencode on [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B),
trained for 400 steps on 550 SmolDataEnvs tasks (300 medium, 250 hard) and 230 traj2envs tasks. Setup and shared
settings: [../README.md](../README.md). Full hyperparameters: [recipe.yaml](recipe.yaml).

| | HF Jobs | Local (untested) |
|---|---|---|
| Train | `bash train_hf_jobs.sh` (h200x2, ~48h) | `bash train_local.sh` (2 GPUs) |
| Eval | `bash eval_hf_jobs.sh` (h200) | `bash eval_local.sh` (1 GPU) |

Model-specific flags:
- LFM3 is not in released vLLM yet. The launcher builds vLLM at commit `fac2ce2e`
  (`--vllm-commit`) and overlays three model files from
  [atmikshetty/vllm@5f67fbcb](https://github.com/atmikshetty/vllm/tree/5f67fbcbb2336b0e551c0df2b4c0eb51b030c553)
  (`--vllm-overlay`).
- `--trust-remote-code` for both the trainer and vLLM.
- `--tool-call-parser qwen3_coder --reasoning-parser qwen3`, `--token-budget 65536`
- The model is small, so the three trainers share GPU 1 (`--train-device 1,1,1`).

Released checkpoints (job `6aedb4820e0338d1bb8107eb`):

| Harness | Step | Repo |
|---|--:|---|
| pi | 400 | `harness-hub/LFM3-1.7B-pi` |
| hermes | 400 | `harness-hub/LFM3-1.7B-hermes` |
| opencode | 400 | `harness-hub/LFM3-1.7B-opencode` |
