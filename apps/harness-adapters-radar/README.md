---
title: Harness Adapters
emoji: 🧭
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
header: mini
pinned: false
short_description: Explore harness adapters and their claimed benchmark results
tags:
- radar
- harness-adapter
- evaluation
---

# Harness Adapters

[Open the Space](https://huggingface.co/spaces/harness-hub/harness-adapters-radar).

Collect harness adapters from Hugging Face, download their READMEs at pinned revisions, and ask an LLM through **Hugging Face Inference Providers** to extract claimed token counts, tool calls, decoding speed and evaluation results. The static dashboard groups those claims by base model, benchmark and metric.

## Collect and run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and authenticate with `hf auth login` or `HF_TOKEN`. Inference calls use your Inference Providers credits/billing and require inference permission. Credentials stay in the collector; the public frontend never receives a token.

```sh
uv run collect.py
python3 -m http.server 8000
```

Open <http://localhost:8000>. A snapshot is included at `data/radar.json`.

```sh
# Collect specific repositories without tag/lineage expansion
uv run collect.py --only-specified --repo owner/model

# Choose an Inference Providers model and provider
uv run collect.py --model Qwen/Qwen3-235B-A22B-Instruct-2507 --provider deepinfra

# Re-extract one pinned README from the existing inventory, retaining other entries
uv run collect.py --snapshot data/radar.json --repo owner/model

# Re-extract every harness-linked README using current metadata/revisions
uv run collect.py --snapshot data/radar.json --harness-only --refresh-metadata \
  --progress .cache/harness-progress.json --output .cache/harness-refresh.json

# Revalidate cached replies with current rules, without new inference
uv run revalidate.py --snapshot .cache/harness-refresh.json --output data/radar.json

# Re-extract all pinned READMEs, including general lineage candidates
uv run collect.py --snapshot data/radar.json

# Tags only; no lineage expansion
uv run collect.py --lineage-depth 0

# Explicit offline alternative to LLM extraction
uv run collect.py --extractor regex
```

Defaults: `Qwen/Qwen3-235B-A22B-Instruct-2507`, provider `deepinfra`, three concurrent inference calls. Override with `--model`, `--provider`, `HF_INFERENCE_MODEL`, or `HF_INFERENCE_PROVIDER`. `--provider auto` uses Hub routing. The old parser is available only through the explicit `--extractor regex` option; provider failures do not silently fall back to it.

## README → LLM → claims

`llm_extraction.py` sends the full README in overlapping chunks to `InferenceClient.chat_completion`, with a strict JSON schema. The prompt asks for the repository model's own measurements and preserves benchmarks, subsets, effort, budget, hardware, quantization, paired base values and whether a statistic is a mean, median or total. Training hyperparameters, other models' results and inferred TPS are excluded. The README is treated as data, not instructions; there are no tools or credentials in the prompt.

Every claim must contain a README excerpt and exact printed numeric literals. Whitespace and Markdown emphasis/code formatting can be matched back to the exact original source text; altered words and numbers are rejected. Local validation checks:

- The excerpt belongs to the actual submitted README chunk.
- The LLM copies numeric literals as strings. Local code derives their numeric values, including `k` scaling and solve fractions, instead of asking the LLM to calculate. Explicit arrow pairs use a declared base/model order.
- Units match metric kinds; missing values are never zero-filled.
- Counts and speeds are finite and nonnegative; ambiguous efficiency percentages are rejected.

This checks quotation and arithmetic, not the truth of a publisher's claims or perfect semantic attribution by the model. It does not independently reproduce benchmarks.

A single-attempt evaluation can be labeled pass@1 when the README explicitly states one attempt per task in the evaluation section. Signed tool/token changes such as −39% are normalized to 61% of base. Explicit base-to-adapter multipliers are also preserved as reported ratios. Prompt-processing speed is kept separate from decoding TPS.

The collector constructs pinned source URLs/line anchors locally and records the model, provider, prompt version, README hash, token usage, request count and rejected claims. Successful extraction is cached in `.cache/extraction` by README content, repository/revision, model/provider, prompt version and chunk settings. Re-running unchanged inputs uses the cache. Truncated completions are retried with smaller chunks rather than accepting incomplete JSON; transient provider errors have bounded retries.

`--snapshot` reuses existing inventory and revisions; it does not fetch newer metadata. With `--repo`, only selected entries are re-extracted. A failed refresh retains the previous measurements marked stale, records the failed attempt, and exits nonzero. A fresh collection records an errored entry. Partial validation keeps valid claims while recording rejections. Provider errors are not mistaken for an empty successful extraction.

New LLM extractions have `method: inference-providers`. Older snapshot entries retain their original extraction methods until refreshed; they are not relabeled as LLM results.

## Discovery and model families

`adapters.json` configures tags (official `harness-adapter` plus plural `harness-adapters`), explicit `repos`, `lineage_depth` (default 1), and optional curated claims.

Discovery exhausts paginated Hub iterators without a model limit. It unions tagged/specified repos, follows declared parents, queries descendants of the seeds and adapter/fine-tune siblings of their base models. Higher `--lineage-depth` follows additional descendant generations. Root ancestry, direct bases, relationship type, discovery reasons and incomplete lineage are retained. A merge can appear in more than one base-model pill.

A lineage candidate is not necessarily harness-specific. Expanding around base models can discover thousands of general fine-tunes. Metadata gaps are not inferred from repository names. `--only-specified` skips expansion. `--lineage-depth 0` keeps tag discovery without lineage.

## Reading the results

The dashboard shows tagged, explicitly specified, or metadata-linked harness repos. Each row has the adapter publisher avatar, base organization logo and harness product logo. **Base model** groups available models by their original Hub organizations and supports filtering by organization or individual model; unspecified and unresolved derivative entries are omitted from the filter. **Harness** filters by product using logos. **Sort By** selects the ranking metric. These filters combine. Search, the Top 5 section and decoding speed are omitted from the dashboard; the full raw inventory and extracted speed claims remain in the raw snapshot.

Terminal-Bench (2.x) and SWE-bench reports are combined into per-metric averages. Less widely reported benchmark families and experimental Terminal-Bench versions are omitted from this simple view. Original benchmark names and evaluation contexts remain in the raw collection. `python3 identities.py` refreshes the bundled public Hub avatars and harness logos; unknown identities use initials. Oh My Pi, OpenCode, Pi and Hermes logos are downloaded from [omp.sh](https://omp.sh/), [opencode.ai](https://opencode.ai/), [pi.dev](https://pi.dev/) and [hermesagent.com](https://hermesagent.com/). Logo source URLs are recorded in `assets/identities.json`.

Thin amber lines mark **base-model references per harness**, sourced only from pinned `harness-hub` reports. Consecutive references stack together between adapter rows; each shows the model and harness identities, with scores on hover or keyboard focus. They follow the same filters and sort positions; numbered ranks count adapters only. `baselines.py` reads explicit percentage cells from named base-model columns, supplemented by source-grounded paired base values. It retains benchmark, metric, context, quoted row/header and pinned report URL. Repeated benchmark/metric/value/context combinations across releases are deduplicated before averaging. Rare benchmarks, ambiguous metrics/units and multi-base reports are omitted; metrics without a base report remain missing. Scores from different budgets or thinking settings can still differ; these rows summarize reports, rather than represent a matched comparison for every adapter.

The collector and revalidation script rebuild these references. To refresh them alone without new inference, run `uv run baselines.py`.

Summary cells show equal-weight arithmetic means of distinct reported evaluations, with report counts and ranges. Single-attempt pass@1, resolved-rate and accuracy scores have separate columns. Missing cells show a reason: other evaluation metrics, an unknown scale, median-only measurements, a missing paired base, an incomplete extraction, or a failed refresh. No missing value is replaced by zero.

These are macro averages, not pooled task-weighted success rates. Budgets, task subsets and serving configurations may differ. Missing values stay blank; ties share ranks. `avg@3`, `pass@3`, `pass^3` and `pass@1` stay separate; pass^3 means success in all three runs. Only explicit percentage benchmark scores enter percentage aggregates; a unitless `0.8` is not rescaled to `80%`.

For paired tool calls and output tokens:

```text
percentage of base = 100 × adapter / base
11 / 10 calls = 110%     10% more calls
8 / 10 calls = 80%       20% fewer calls
```

Efficiency aggregates average those per-report ratios, excluding medians. When scoped paired counts are available, unscoped reduction headlines are excluded from averages to avoid counting the same evaluations twice. A declared percentage reduction converts to `100 − reduction`. Missing/zero base counts yield no ratio. Model requests/turns are not tool calls; total output tokens are separate from visible/reasoning-only tokens. TPS requires an explicit speed claim.

Benchmark grouping normalizes names while preserving known versions/variants: Terminal-Bench 2.1 differs from 4.1, and SWE-bench Pro differs from Verified. Original labels, excerpts and provenance remain in the raw collection. Rows navigate to model repositories, without note dialogs.

## Curated claims

Optional `claims` in `adapters.json` are keyed by repository ID. Include `kind` (`benchmark`, `tps`, `tool_calls`, `output_tokens`), `benchmark`, `metric`, `context`, finite `value`, `unit`, `direction`, pinned HTTPS Hugging Face `source`, and literal `evidence`. Paired efficiency can also include `base_value`, `comparator` and `statistic`. Curated claims are marked separately from automatic extraction.

## Deploy

```sh
# Package without publishing
uv run deploy.py

# Publish the static Space
uv run deploy.py --repo harness-hub/harness-adapters-radar --publish
```

Deployment uses the saved `harness-adapters-space` Hub login when available, falling back to the current Hub authentication. It uses a file allowlist and a minified copy of the full snapshot. Credentials, extraction caches, tests, attachments and preview exports are excluded. Static hosting does not run inference automatically: collect locally, then redeploy to publish updates. Source code is included in the Space repo.

Styling follows the cream palette, off-white surfaces, Chewy display type, Source Sans 3 body type and IBM Plex Mono labels of [Chunte/HFBA](https://huggingface.co/spaces/Chunte/HFBA).

## Checks

```sh
uv run --with huggingface-hub --with pyyaml --with jsonschema python -m unittest discover -s tests -v
node tests/test_radar.cjs
node tests/test_metric_coverage.cjs
node --check app.js
uv run --with playwright python tests/check_dashboard.py
```

References: [model lineage](https://huggingface.co/docs/hub/model-cards#specifying-a-base-model), [Inference Providers structured output](https://huggingface.co/docs/inference-providers/en/guides/structured-output).

The animated title mascot is [Huggy Pop from Chunte/HFBA](https://huggingface.co/spaces/Chunte/HFBA/blob/main/images/Huggy%20Collection%202026/Huggy%20Pop.gif), bundled at `assets/huggy-pop.gif`.

## Daily cloud jobs

The public results dataset is [`harness-hub/harness-adapters-radar`](https://huggingface.co/datasets/harness-hub/harness-adapters-radar). The dashboard fetches its `snapshot.json`, with the bundled snapshot as an outage fallback. Queryable JSONL configurations expose adapter metadata, attributed claims and base-model reference measurements.

Two Hugging Face CPU Jobs run daily, without depending on this computer:

| Job | UTC schedule | Behavior |
| --- | --- | --- |
| Values | 07:00 | Discover current tagged and confirmed harness adapters, check pinned READMEs, extract changed content through Inference Providers and atomically publish the snapshot and tables. |
| Tag PRs | 08:00 | Discover likely adapters, require model-card or declared-parent evidence, and propose the canonical `harness-adapter` tag. |

Value refreshes reuse complete, unchanged README extractions. Completed extractions are checkpointed every ten repositories and recovered after interrupted runs. Extraction failures retain prior values with stale status; failed identical READMEs have a seven-day retry cooldown. Unrelated lineage candidates are not sent to the LLM. Readme-confirmed repositories retain their evidence even before a tag PR is merged. Private repositories are excluded from new collection.

Tag PRs preserve existing card metadata and body text, pin the commit they modify and check discussion history before opening a PR. Existing or closed tag PRs are not reopened. Each run opens at most 25 confirmed PRs, leaving remaining candidates for the next daily run. Ambiguous tag formatting or evidence is skipped and recorded. PR outcomes are stored separately from values in `state/tag_prs.json` and `runs/tag-prs/`, so the two jobs do not overwrite each other's state.

`automation_entry.py` downloads only this project's code/config from a pinned Space commit. The job token is passed via encrypted Jobs secrets, never command arguments or public environment variables. `schedule_jobs.py` installs schedules idempotently by project/task labels and disables overlapping runs. Updating a pinned code release requires explicitly replacing that project's schedules; unrelated jobs are never changed.

```sh
# Initialize the dedicated results dataset from the existing snapshot
uv run radar_jobs.py seed --snapshot data/radar.json

# Read-only live previews; do not make inference calls or create PRs
uv run radar_jobs.py refresh --dry-run --no-inference --max-repos 5
uv run radar_jobs.py tag-prs --dry-run --max-repos 20

# Run one complete job manually
uv run radar_jobs.py refresh
uv run radar_jobs.py tag-prs

# Install schedules after publishing the job source to the Space
uv run schedule_jobs.py --revision <space-commit-sha>
```

The `harness-adapters-automation` login in the standard Hub credential store is a fine-grained token with three permissions: **Make calls to Inference Providers** on your account (`inference.serverless.write`), **Interact with discussions / Open PRs** on public repositories (global `discussion.write`, which the Hub checks when a commit opens a PR), and **Write to repositories** in `harness-hub` (`repo.write`) for the results dataset. [This link](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=harness-adapters-automation&ownUserPermissions=inference.serverless.write&globalPermissions=discussion.write&orgs=harness-hub&orgPermissions=repo.content.read&orgPermissions=repo.write) prefills them, and `schedule_jobs.py` checks them before installing schedules. Inference usage bills to the token owner's account. Jobs-management access can use the same token; otherwise scheduling uses the connected account's Jobs login. Schedule/run IDs and links are saved in `.cache/automation-schedules.json`; code and credentials are kept separate.

API references: [scheduled Jobs and encrypted secrets](https://huggingface.co/docs/huggingface_hub/en/guides/jobs), [model-card PRs](https://huggingface.co/docs/huggingface_hub/en/guides/model-cards).
