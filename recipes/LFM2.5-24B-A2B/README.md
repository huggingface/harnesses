# LFM2.5-24B-A2B harness adapters

LoRA adapters for pi, hermes and opencode on [`LiquidAI/LFM2.5-24B-A2B`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B),
trained for 200 steps on 300 SmolDataEnvs tasks (100 medium, 200 hard) and 230 traj2envs tasks. Setup and shared
settings: [../README.md](../README.md). Full hyperparameters: [recipe.yaml](recipe.yaml).

| | HF Jobs | Local (untested) |
|---|---|---|
| Train | `bash train_hf_jobs.sh` (h200x4, ~36h) | `bash train_local.sh` (4 GPUs) |
| Eval | `bash eval_hf_jobs.sh` (h200) | `bash eval_local.sh` (1 GPU) |

Model-specific flags:
- `--tool-call-parser lfm2 --reasoning-parser qwen3`
- vLLM on GPU 0 and one trainer per harness on GPUs 1, 2 and 3 (`--train-device 1,2,3`)

Released checkpoints (job `6aedb47a0e0338d1bb8107e8`):

| Harness | Step | Repo |
|---|--:|---|
| pi | 170 | `harness-hub/LFM2.5-24B-A2B-pi-v2` |
| hermes | 50 | `harness-hub/LFM2.5-24B-A2B-hermes-v2` |
| opencode | 160 | `harness-hub/LFM2.5-24B-A2B-opencode` |
