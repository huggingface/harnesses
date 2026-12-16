# Harnesses

A harness adapter tunes a language model for a specific agent, such as Pi, Hermes or Codex. This repository brings together the tasks used for training, the training and evaluation scripts, and two apps for comparing published results.

## Data

The [data pipeline](data/) builds coding tasks, checks them in isolated environments and scores model attempts. Run the commands in the data guides from `data/`. For example, to download the public release and verify its checksums, use Python 3.11 or later and a fresh output directory.

```sh
cd data
python3 replay/baseline.py runs/public-replay
```

## Recipes

The [recipe index](recipes/) lists models, harnesses and compute requirements. Each model directory contains its configuration and launch scripts. The [shared scripts](recipes/scripts/) run training and evaluation. Check the hardware settings before launching a paid Hugging Face Job.

The recipes come from [TRL Recipes at revision `46450f5`](https://huggingface.co/spaces/trl-lib/trl-recipes/tree/46450f518075cf53fd30f57ce768d7353f1c3a72/recipes/harness-adapters).

## Apps

Run each app’s build and test commands from its own directory.

- [Harness Adapters Radar](apps/harness-adapters-radar/) compares benchmark scores, token counts and tool calls reported in model cards. [Open the dashboard](https://huggingface.co/spaces/harness-hub/harness-adapters-radar).
- [Run Radar](apps/run-radar/) shows the training settings for each adapter and links to the sources for individual values. [Open the dashboard](https://huggingface.co/spaces/harness-hub/harness-adapter-run-radar).

## T3 skills

The [skills guide](.agents/skills/README.md) covers two skills for T3 Code. Use [HF T3 Cluster Connect](.agents/skills/hf-t3-cluster-connect/SKILL.md) to connect Desktop to your own Hugging Face cluster account. [Msgboard Share](.agents/skills/README.md#set-up-msgboard-share) includes the `t3-share` CLI for sharing a thread through your own msgboard guest.
