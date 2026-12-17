# Atlas repair benchmark at 65,536 tokens

DeepSeek V4.1 Flash 1214 solved five attempts and Qwen4 solved four. All five
models stopped before the previous 8,192-token cap. The longest response used
5,479 tokens. The scores changed across fresh samples, so this run cannot
establish that a higher cap improves performance.

## Results

Table 1-1 shows tests passed out of 25. Each attempt starts with the same files,
without feedback. The two score columns count attempts that passed all 25 tests.
The [previous run](../recent/README.md) included LFM3 in place of Kimi.

**Table 1-1.** Atlas results on December 15, 2026. Timing and cost refer to the 64k run.

| Model | Try 1 | Try 2 | Try 3 | Try 4 | Try 5 | Solved at 8k | Solved at 64k | Longest output | Median time | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash 1214 | 25 | 25 | 25 | 25 | 25 | 4/5 | 5/5 | 5,479 | 36.1 s | $0.00678 |
| Qwen4 35B A3B | 25 | 25 | 25 | 25 | 24 | 0/5 | 4/5 | 2,260 | 6.9 s | $0.00353 |
| Kimi K3.1 Pro | 24 | 24 | 24 | 24 | 24 | n/a | 0/5 | 1,113 | 16.2 s | $0.05455 |
| Inkling 2 Mini | 24 | 24 | 24 | Tool call | 24 | 0/5 | 0/5 | 2,512 | 6.0 s | $0.00266 |
| GLM-5.3 Flash | Missing class | 24 | Missing class | Missing class | 19 | 0/5 | 0/5 | 1,068 | 5.3 s | $0.00223 |

Of the 21 submissions that ran the full suite, 12 failed. All 12 missed the
[reserved-placeholder test](../../tasks/uc6-template-atlas-cfde8c1a/environment/before/test_app.py#L63).
It was the only failure in 11 submissions, including all five Kimi attempts.

Four submissions failed during test collection. Three GLM files omitted the
required `TemplateSecurityError` class. Separate imports in offline Python 3.12
containers confirmed all three failures and a successful control import.
Inkling returned a tool call as plain text in its fourth attempt. The harness
did not execute the tool. These four submissions scored zero and have no test count.

The [25 scored requests](results.json) cost $0.06975 according to the provider.
The first request for Inkling's first slot [raised a ValueError](request-errors.jsonl)
before the harness saved a receipt. The harness recorded no cause or cost for it.
We retried that slot once, for 26 requests in total. Median time measures each
scored request from submission to response and excludes Docker grading.

## Selection and settings

The [snapshot](models.json) records release sources, provider limits and Hub ranks.
The five models were released between June 15 and December 15, 2026 and ranked
1, 2, 4, 7 and 16 among [trending models with a provider](https://huggingface.co/models?inference_provider=all&sort=trending).
Their Hub repositories contain 26.4 billion to 2.78 trillion stored tensor elements.
These counts include auxiliary weights and differ from active parameter counts.

The [router catalog](https://router.huggingface.co/v1/models) listed an 8,192-token
output limit on LFM3's only route. [Kimi K3.1 Pro](https://www.kimi.com/code/docs/en/kimi-code/whats-new.html)
replaced it. Hugging Face Inference Providers routed all requests to DeepInfra.
Each used `max_tokens=65536`, `temperature=0.6` and `reasoning_effort=low`.
The four returning models kept their provider, prompt and sampling settings.
Hub revisions identify the listings at selection time. The router does not
attest the precise weights served.

The [generator](../generate.py) sent only the task instruction, README, starter
and visible tests. The [grader](../grade.py) checked each file hash and ran the
separate offline Harbor verifier on Linux ARM64. The [reporter](../report.py)
matches request hashes, completion IDs, providers and the task checksum.

## Reproduce the run

From the project root, rebuild the report from the saved verdicts in this workspace
without making inference requests.

```sh
.local/benchmark/venv/bin/python -m benchmark.report .local/cap64k/jobs .local/cap64k/recheck.json
cmp benchmark/cap64k/results.json .local/cap64k/recheck.json
```

For a fresh run, start Docker and configure inference access with `hf auth login`.
The default manifest requests five samples per model. Generation is billable.
Reusing the same directory preserves completed requests.

```sh
run=.local/atlas-64k-repeat
uv venv --python 3.12 "$run/venv"
py="$run/venv/bin/python"
uv pip install --python "$py" harbor==0.27.0 huggingface-hub==2.1.1
"$py" -m benchmark.generate "$run/answers"
"$py" -m benchmark.grade "$run/answers" "$run/jobs"
"$py" -m benchmark.report "$run/jobs" "$run/results.json"
```
