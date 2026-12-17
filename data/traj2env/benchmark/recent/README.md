# Atlas repair benchmark at 8,192 tokens

The [65,536-token run](../cap64k/README.md) keeps four of these models and replaces
LFM3 with Kimi K3.1 Pro to support the larger output budget.

DeepSeek V4.1 Flash 1214 passed all 25 tests on four of five attempts. The other
four models did not solve the task. Of the 19 submissions that ran through the
full test suite, 15 failed. All 15 missed the [test for rejecting a reserved
placeholder](../../tasks/uc6-template-atlas-cfde8c1a/environment/before/test_app.py#L63).
That was the only failure in 11 submissions.

## Results

Table 1-1 shows the number of tests passed on each fresh attempt. A solve requires
25 out of 25. Median request time excludes grading. Cost covers all five requests
per model. The release dates link to the publishers' announcements or model cards.

**Table 1-1.** Atlas results on December 15, 2026. All dates are in 2026.

| Model | Released | Try 1 | Try 2 | Try 3 | Try 4 | Try 5 | Solved | Median | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek V4.1 Flash 1214 | [Dec 14](https://api-docs.deepseek.com/updates/) | 25 | 25 | 25 | 24 | 25 | 4/5 | 22.2 s | $0.00423 |
| GLM-5.3 Flash | [Aug 26](https://docs.z.ai/release-notes/new-released) | 24 | 24 | 19 | 20 | 20 | 0/5 | 7.0 s | $0.00309 |
| Qwen4 35B A3B | [Dec 4](https://huggingface.co/blog/qwen4) | 24 | 24 | 24 | 20 | 24 | 0/5 | 4.4 s | $0.00308 |
| Inkling 2 Mini | [Nov 20](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 24 | 24 | 24 | Tool call | 24 | 0/5 | 3.9 s | $0.00287 |
| LFM3 1.7B | [Oct 27](https://www.liquid.ai/blog/lfm3) | Cap | Cap | Cap | Cap | Cap | 0/5 | 23.5 s | $0.00848 |

LFM3 reached 8,192 tokens without returning a file on every attempt. Harbor graded
the unchanged starter, which passes six tests. The table gives LFM3 no credit for
those tests. Inkling's fourth response contained a tool call in plain text. The
harness executed no tool. Python rejected the text during test collection, so
that attempt has no test count. All six incomplete attempts count as unsolved.
The [25 provider receipts and Harbor verdicts](results.json) total $0.02176.

Three models also appeared in the [6,144-token run](../README.md). DeepSeek again
solved four attempts and returned a complete file on all five this time. Qwen4
went from two solves to zero. LFM3 returned no file in either run. Five fresh
samples per model on a single task cannot isolate the effect of the higher cap.

## Model selection and grading

The [model snapshot](models.json) records the release window of June 15 through
December 15, 2026. The five models ranked 1, 2, 5, 16 and 22 among [trending
models with a provider](https://huggingface.co/models?inference_provider=all&sort=trending).
They span 1.7 to 763.2 billion stored tensor elements, including auxiliary weights.
Active parameter counts can differ. The Hub revisions identify listings at
selection time. The router does not attest the precise weights served.

The [provider catalog](https://router.huggingface.co/v1/models) listed one route
for LFM3, Liquid, with an 8,192-token output limit. This set the highest shared
cap. DeepInfra served the other four models with `reasoning_effort=low`. Liquid
did not advertise this option. Each request used temperature 0.6 and the same
prompt as the first run. Models saw the instruction, README, starter and public
tests. They received no tools, feedback or reference solution.

The [grader](../grade.py) checked each file's hash and used a separate offline
Harbor verifier on Linux ARM64. The [reporter](../report.py) checks request
hashes, provider names, completion IDs and the task checksum before aggregating.

## Reproduce the run

Run the following from the project root with Docker running and Hugging Face
inference access configured through `hf auth login`. A fresh run makes 25 billable
requests. Select [this run's manifest](models.json) at each step.

```sh
run=.local/atlas-recent-repeat
uv venv --python 3.12 "$run/venv"
py="$run/venv/bin/python"
uv pip install --python "$py" harbor==0.27.0 huggingface-hub==2.1.1
"$py" -m benchmark.generate "$run/answers" --manifest benchmark/recent/models.json
"$py" -m benchmark.grade "$run/answers" "$run/jobs" --manifest benchmark/recent/models.json
"$py" -m benchmark.report "$run/jobs" "$run/results.json" --manifest benchmark/recent/models.json
```

In this workspace, rebuild the report from the saved verdicts without any
inference requests and compare it with the original report.

```sh
.local/benchmark/venv/bin/python -m benchmark.report .local/recent/jobs .local/recent/recheck.json \
  --manifest benchmark/recent/models.json
cmp benchmark/recent/results.json .local/recent/recheck.json
```
