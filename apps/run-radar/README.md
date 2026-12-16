---
title: run-radar
emoji: 🧩
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
header: mini
pinned: false
short_description: Harness Adapters
tags:
- harness-adapter
- training
- lora
- trl
---

# run-radar

Harness Adapters

The leaderboard shows one training run per row. The first ten rows cover ten different base models. Open an adapter to check the training method, library and sources. Five runs include a launch command for HF Jobs.

## A quick demo

1. Select **Inkling-2-Mini** in the base model filter. Click **2e-5** in the learning rate column. Nine runs match. Select **Pi** in the harness filter to narrow the list to two.
2. Open **Inkling-2-Mini-pi-adapted**. Check the learning rate against the [pinned card](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted/blob/4e7750385d9ca0354f6dcdfb0cd58e1ffb30e68c/README.md#L408). Select **Launch Job** in the **Library** column or in the run details to review the command and its compute requirements. Opening the panel costs nothing.
3. Switch the harness to **Hermes** and open **Inkling-2-Mini-hermes-adapted**. Both runs have rank 32 and eight rollouts per task. The tool bonus fades out after 30 calls for Pi and 15 for Hermes. The [TRL guide](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/af7333ac4b92f017d38fcac8636ea8db974864b3/recipes/harness-adapters/Inkling-2-Mini/README.md#L21) lists no Hermes preset.

## How to read the leaderboard

Each colored cell shows the reported parameter value. Darker cells mean more runs use that exact value for that parameter. For example, 23 runs use a learning rate of `2e-5`. The heatmap always uses the same 45 runs as its reference, so filtering the rows preserves the colors. Frequency alone cannot tell you which settings improve quality.

- Drag either end of the **Base size** slider to select a range. Both bounds include the displayed model size. Move the handles together to select one size, or use the arrow keys to step between sizes. Select **Size** to sort by parameter count.
- Combine the **base model**, **base size**, **harness** and **framework** filters. The counts in each menu reflect your other filters. **All frameworks** removes only the framework constraint.
- Hover over a cell to see how many runs share that value. Screen readers announce the same count. Select a value to show matching runs, then open an adapter to see the source for that setting. Select the value again to remove that constraint.
- Use **Columns** to choose among 17 parameters grouped under **Optimization**, **Sampling**, **LoRA** and **Reward shaping**. **Restore defaults** brings back the original seven columns. On desktop, select a column heading to sort it.
- A dash means the setting was unavailable or inapplicable. Zero dropout is a reported value. **Step** identifies the released checkpoint or update within the training stage. **Learning rate** gives the initial or peak value for a schedule.

The **Size** column uses the base model’s total stored parameter count from Hub `safetensors.total`, rounded to billions. Open a run to see the exact count and its pinned source. For mixture-of-experts models, this includes inactive experts. Some model names omit embeddings or other components. For example, [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md) includes additional embedding and multi-token prediction weights, bringing its [stored total](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/revision/c93e56b88723044caa5fb44d752795e41f7a0cc8?expand=sha&expand=safetensors) to 56.8B.

Of the 45 runs, 23 report **Thinking mode**. Eight disabled thinking (`none`), six used `high`, and seven used `xhigh`. [Nanbeige](https://huggingface.co/harness-hub/Nanbeige4.3-3B-pi-adapted/blob/ee3d3cc9659ed26e708e96b30b5b5d0e4a314722/README.md#L271) enabled thinking without specifying an effort level (`on`). The [Tinker run](https://huggingface.co/nakranivaibhav/Inkling-2-Mini-opencode-rl/blob/b228f7dd5d5891615e9f4c1a0da86db6b08839c2/training_config.json#L15) gives a numeric effort of `0.9`. The other 22 runs leave the setting unspecified.

## Sources and extraction

The [December 15 Radar inventory](https://huggingface.co/datasets/harness-hub/harness-adapters-radar/blob/694ce78b39eb8d50773afaf4231e26a89a12b6df/data/adapters.jsonl) lists 371 repositories. We reviewed 48 runs from that inventory and added one [Gemma 4 26B Pi run](https://huggingface.co/Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3/blob/70f8b1b38def2655cd9fffac5294ee5f89d67d23/README.md#L34) directly from the Hub. Its author published merged weights with the [original LoRA config](https://huggingface.co/Shahin43/gemma4-26b-a4b-pi-warehouse-rl-v3/blob/70f8b1b38def2655cd9fffac5294ee5f89d67d23/original_adapter_config/adapter_config.json). The [Gemma 4 12B Hermes run](https://huggingface.co/Sawata97/Gemma-4-12B-it-hermes-adapted/blob/0aec8184812c0546356728070f15f0b2ddd4bb27/TRAINING_NOTES.md#L84) has its own training notes and a separate LoRA folder.

The Space shows the GRPO and Async GRPO runs together. The two SFT and two GSPO runs remain in the source snapshot for the extraction checks. We skipped mirrors, pure conversions, checkpoint blends, and intermediate releases of the same run. Many other candidates have not been reviewed.

The collector uses immutable model revisions and reads small public text files. It extracts training tables, verifies reviewed lines and values in prose, and reads LoRA rank, alpha, dropout and target modules from the adapter config. It also reads an explicit Tinker training config. Source file hashes, original text and line numbers accompany the settings. Dataset links identify the data named by the author. The exact data revision can still be unknown.

Thinking mode comes from training settings or statements that explicitly describe training. A serving example or evaluation result alone is insufficient. We group “thinking off” and `enable_thinking=false` under `none`. For [Inkling OpenCode](https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted/blob/4e3d1b47c9de6dca6c61583ab0d44fe9a92cce92/README.md#L268), the card specifies the default effort. The [release script](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/af7333ac4b92f017d38fcac8636ea8db974864b3/recipes/harness-adapters/Inkling-2-Mini/train_hf_jobs.sh#L39) identifies that default as `high`. Expanding the setting shows both sources.

A local [Qwen3 4B Instruct GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) independently proposed seven common fields. We checked learning rate, checkpoint step, group size, temperature, gradient accumulation, micro-batches and maximum staleness. On this same development sample, 21 candidate fields failed the initial checks. Of the 185 remaining suggestions, **179 matched** the reviewed field, line and literal. Six were excluded from attribution. Across those seven fields the curated snapshot contains 226 settings, including values read from configuration files. The app marks matches in the evidence panel. The checked values take precedence. These figures describe this pass only.

The five [Inkling presets](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/af7333ac4b92f017d38fcac8636ea8db974864b3/recipes/harness-adapters/Inkling-2-Mini/train_hf_jobs.sh#L49) are pinned to a specific TRL commit. No training runs in this Space. Running a copied command submits a **paid** Job and uses HF Sandboxes. The presets request four B200s. The original runs used four B300s under Slurm. The authors [flag the Jobs presets as untested](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/af7333ac4b92f017d38fcac8636ea8db974864b3/recipes/harness-adapters/Inkling-2-Mini/README.md#L42). The reported settings can be incomplete. Reproducing a run may require additional details from its authors.

## Rebuild

The deployed page is a self-contained HTML file. The editable source and snapshot are in the Space's source directory. Use Python 3.11+ from that directory.

~~~sh
python3 pack.py /tmp/harness-adapter-run-radar.html
python3 test_recipes.py
# Re-read the pinned public inputs and compare with the bundled data
python3 extract_recipes.py --check
# After fetching once, the same check works offline
python3 extract_recipes.py --offline --check
# Run the interaction checks with Playwright and its Chromium binary installed
uv run --with playwright python check_space.py
~~~

To try the optional LLM pass, install llama.cpp and supply a local Qwen3 Instruct GGUF. The run used llama.cpp build 9890 with Q4_K_M. The script processes numbered training excerpts locally, constrains the response to a fixed schema, and checks quoted literals and source lines. It never writes to the Space. Check the output against the original cards before replacing the stored proposals.

~~~sh
python3 suggest.py --gguf /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf > /tmp/run-proposals.txt
~~~

To extend the sample, add a reviewed entry to the catalog. For a release outside the pinned inventory, include its immutable Hub revision. Pin each new base model in `base_models.json`. Refresh the proposals for the catalog, then run the collector without the check flag and rebuild. Recheck all prose line references if changing the Radar revision. The Space has no refresh schedule, credential or inference requirement.

Model cards and published assets retain their respective licenses. The header uses the [Harness Hub](https://huggingface.co/harness-hub) organization avatar. Model and organization avatars come from the Hub. Harness marks come from [Pi](https://pi.dev/), [Hermes](https://hermesagent.com/), [OpenCode](https://opencode.ai/) and [Oh My Pi](https://omp.sh/), as bundled in [Radar](https://huggingface.co/spaces/harness-hub/harness-adapters-radar).

Library marks come from [TRL](https://huggingface.co/trl-lib), [Tinker](https://thinkingmachines.ai/tinker/), [Halo](https://github.com/whitecircle/halo/blob/main/logo.png), [PyTorch](https://pytorch.org/) and [SkyRL](https://github.com/skyrl-project). They are bundled with the page for offline use.

The size filter follows the original [Run Radar](https://huggingface.co/spaces/harness-hub/run-radar) and uses the pinned catalog. The page uses Radar’s palette and typefaces. The Latin web fonts from Fontsource are bundled for offline use. Chewy is distributed under Apache 2.0, and Source Sans 3 and IBM Plex Mono under the SIL Open Font License 1.1. The license texts are included in the HTML and the source fonts directory.
