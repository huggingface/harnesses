# Atlas repair benchmark at 6,144 tokens

This page records the original run. The [8,192-token run](recent/README.md) and
[65,536-token run](cap64k/README.md) use models released in the previous six months.

On December 15, 2026, DeepSeek V4.1 Flash 1214 solved four of five attempts and Qwen4
solved two. Each solution had to pass all 25 tests. The three other models scored zero.
This measures repeated attempts on one Python task. The results cannot establish a
general ranking or isolate the effect of model size.

## What the models returned

Each cell in Table 1-1 counts tests passed by one complete submission. The last column
shows the median time from sending a request to receiving its full response, including
requests that reached the output limit. It excludes Docker setup and grading.

**Table 1-1.** Atlas results in request order for each model.

| Model | Try 1 | Try 2 | Try 3 | Try 4 | Try 5 | Solved | Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Cut off | 25 | 25 | 25 | 25 | 4/5 | 35.0 s |
| [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 25 | 24 | 24 | 24 | 25 | 2/5 | 5.9 s |
| [GPT-OSS 120B](https://huggingface.co/openai/gpt-oss-120b) | 24 | 23 | 19 | 23 | 24 | 0/5 | 20.1 s |
| [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 14 | 13 | 18 | 14 | 6 | 0/5 | 4.7 s |
| [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | No file | No file | No file | No file | No file | 0/5 | 23.3 s |

Qwen4's three misses and all five GPT-OSS submissions failed the test for rejecting
`{{__class__}}`. That was the only failing test in all three Qwen4 misses and two
GPT-OSS attempts. DeepSeek returned four complete files, all of which passed.

Six responses reached the 6,144-token limit. DeepSeek's first file ended mid-generation.
Harbor recorded zero by exit code because pytest could not collect the tests. The
recorder separately confirmed a Python syntax error. Its test count is unknown.
LFM3 returned no final code in all five attempts. Those trials retained the starter,
which passes six tests on its own. Both kinds of incomplete attempt count as unsolved.
All 25 HTTP requests succeeded. Provider-reported costs totaled $0.01945.

## How the benchmark works

The [model snapshot](models.json) records the Hub query, ranks, revisions and prices.
The five models were selected for size diversity from the first 28 results of the
[Hub's trending list of served models](https://huggingface.co/models?inference_provider=all&sort=trending).
The Hub reports 1.7B to 763.2B stored tensor elements across these repositories.
That count includes auxiliary weights and differs from the number of parameters
used to generate a token. Hub revisions identify the listings at selection time.
The router does not attest the exact weights served.

The [generator](generate.py) used the [Hugging Face chat completions API](https://huggingface.co/docs/inference-providers/en/tasks/chat-completion).
It [pinned the provider](https://huggingface.co/docs/inference-providers/en/routing) to
Liquid for LFM3 and DeepInfra for the other four models. Each fresh request used
temperature 0.6 and a 6,144-token output limit. Qwen4, DeepSeek and GPT-OSS received
`reasoning_effort=low`. The two remaining routes did not advertise that option.
Requests ran concurrently, so latency includes provider load and queueing.

Every model saw the task instruction, original README, starter file and visible tests.
There was no reference answer, tool use, retry after feedback or conversation history.
The [Harbor agent](grade.py) uploaded the first Python code block, or the plain response
if there was no complete block. It checked the file hash before handing off to the
separate offline verifier. The [results](results.json) include completion IDs, request
and submission hashes, token use, timing, costs, test failures and Harbor verdicts.

## Reproduce the run

Run these commands from the repository root with Docker running and `hf auth login`
configured for inference. Generation makes up to 25 billable requests in a fresh
directory. Reusing the same directory reuses completed submissions.

```sh
run=.local/atlas-repeat
uv venv --python 3.12 "$run/venv"
py="$run/venv/bin/python"
uv pip install --python "$py" harbor==0.27.0 huggingface-hub==2.1.1
"$py" -m benchmark.generate "$run/answers" --manifest benchmark/models.json
"$py" -m benchmark.grade "$run/answers" "$run/jobs" --manifest benchmark/models.json
"$py" -m benchmark.report "$run/jobs" "$run/results.json" --manifest benchmark/models.json
```

In this workspace, the original inputs and Harbor logs are in `.local/benchmark/answers`
and `.local/benchmark/jobs`. To inspect the existing run without making more requests,
set `run=.local/benchmark` and use the report command with its existing Python environment.
