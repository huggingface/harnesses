# Why 47 Atlas submissions stayed unchanged

The frozen benchmark remains at **149/216 passes**. Its 47 unchanged submissions came from 19 task variants. All 47 had identical starter and final project hashes. The historical traces show 38 read-only runs ending at 32,768 generated tokens, seven shorter read-only runs, and two OpenCode/GLM runs with 85 rejected edit calls between them. Of those 85 calls, 72 lacked paths and 13 lacked replacement content. The original logs lacked provider finish reasons.

We ran the same 47 task and solver combinations under three conditions. Each case got a fresh session in each condition. All 141 grades are diagnostic. They do not replace scores, change selected parents or modify the published tasks.

**Most unchanged runs ended before the solver sent an edit.** On a fresh run with the original settings, every unchanged project ended with a response that contained neither visible text nor a tool call. Most of those responses spent their token allowance on reasoning. Separate tool failures prevented some attempted writes. Among new runs that did change the project, some missed specific requirements.

## What happened on another sample

With the original settings, **19/47 passed on another draw** and 22 made a net change. The original 47 were selected because they failed without editing. Comparing a new policy only with those historical failures would overstate the improvement.

| Fresh condition | Cases | Project changed | Passed | Edited and failed | Unchanged | Continued | Passed after continuation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original settings | 47 | 22 | 19 | 3 | 25 | 0 | 0 |
| Conditional schema | 47 | 23 | 18 | 5 | 24 | 22 | 8 |
| Flat schema | 47 | 28 | 22 | 6 | 19 | 31 | 8 |

The flat schema and bounded continuation produced **3 more passes** compared with a fresh run of the original settings. In the paired results, 10 cases passed only with the flat condition and 7 passed only with the original settings. Both conditions passed 12 cases. Neither passed 18. Across all three conditions, 33 of the 47 combinations passed at least once.

The first two conditions were interleaved. We added the flat condition after detecting a regression with the conditional schema. This sequencing, fresh model samples and shared ancestry between tasks limit causal claims. The comparison measures a combined change to tool arguments and continuation behavior. It cannot isolate a separate effect for each change or establish a new benchmark pass rate.

## Where an unchanged run stopped

All 25 unchanged controls ended without visible text or a tool call on the last response. In 22 of them, the provider stopped at 32,768 generated tokens. It counted at least 32,766 tokens as reasoning in every one of those responses.

The other 3 ended with a normal stop below the cap. The provider counted every token in those final responses as reasoning. A clean client exit can therefore leave a task untouched. The historical traces lack these counters, so these measurements apply directly to the new runs.

With the flat schema, 31 cases received one continuation within the original time, action and request limits. Of the responses that triggered it, 30 were empty and one contained text without an action. The client received a request to make a focused edit. It had no access to solutions or grader output. After continuation, 14 projects changed and 8 passed. The other 14 flat passes needed no continuation.

| First exit in flat condition | Continued | Edited | Passed |
| --- | --- | --- | --- |
| Length limit | 24 | 10 | 5 |
| Shorter read-only stop | 7 | 4 | 3 |

One example is `catalog--ts-aababa--by--pi-qwen`. In the fresh control the last response stopped at 26,538 tokens, all reported as reasoning. In the flat condition the first session stopped after 27,255 reasoning tokens in the last response. The continuation used nine more requests and produced a passing project.

## What the clients received

Both clients expose the same project tool. A tool call has a name, an operation and arguments. We counted streamed calls, arguments that decoded as JSON objects, required fields for the intended operation, project dispatches, accepted writes and net changes separately.

The initial conditional schema attached a different argument list to each operation using JSON Schema `oneOf`. All 14 Inkling cases in that condition reached the 48-request limit with missing fields. They made 596 read calls without a path. We retained those failures and rejected this schema for future use.

The corrected schema puts `op`, `path`, `old` and `content` at the top level and asks the model to send empty strings for unused fields. It neither guesses missing arguments nor translates unsupported calls into edits. Across 27 synthetic provider checks, the requested arguments arrived on 6/9 original calls, 6/9 conditional calls and 9/9 flat calls. On the full Inkling tasks the flat condition had 0 missing-path reads and 5/14 passes.

Both OpenCode/GLM cases with no accepted edit in the historical sample passed on a new draw with the original settings. One still had 14 rejected edits during the episode. The other had no rejected edits. Those cases show that tool formatting can vary across draws.

The following table covers all 11 GLM cases. The missing-field column counts rejected calls that lacked at least one argument required for that operation. Several calls can come from the same episode.

| GLM condition | Rejected edits | Missing required fields | Net project changes | Passed |
| --- | --- | --- | --- | --- |
| Original settings | 61 | 61 | 8 | 6 |
| Conditional schema | 1 | 0 | 8 | 5 |
| Flat schema | 0 | 0 | 8 | 7 |

The same change had a cost for Qwen. With OpenCode, 1 of 252 tool calls was unrecognized under the original settings. The flat condition produced 234 unrecognized calls out of 499, spread across 10 of 11 runs. With Pi and Qwen, the counts were 4 of 344 and 48 of 423. [Tool-call counts](tool-compatibility.csv) separate this issue from missing arguments and errors decoding a response.

Four OpenCode/Qwen runs with the flat schema hit the 48-request limit. One edited the project. The other 3 made no edits. All 144 HTTP requests across the three unchanged cases succeeded. Those responses contained 144 unrecognized calls, and only 24 valid project actions reached the workspace. A response can contain multiple calls. The original diagnostic counters combine unknown tool names, absent operations and invalid operations. Later instrumentation separates unknown names, missing operations, unknown operations, missing fields and wrong value types. In ten offline fault injections both clients returned feedback and accepted the next valid action. This cannot recover which specific field was wrong in the earlier provider responses. No model reasoning text is in this report.

The flat schema eliminated the rejected GLM edits in this sample. It did not prevent empty responses or incorrect logic. The net gain of three passes is small relative to the 17 pairs that switched outcomes. Keep the new counters and isolate schema and continuation changes in future comparisons. The rejected conditional schema should stay out of the runner.

The separate compatibility patch keeps the original schema by default. It offers an explicit flat-schema option for GLM alone. A second independent option permits a continuation only on a complete stream with no text, no calls and a normal or length stop after read-only actions. The patch also distinguishes malformed calls before dispatch. It passed 49 offline tests, including 36 scripted sessions with the pinned clients. These tests validate client behavior. The 22/47 result belongs to the wider experimental condition. No new score was computed for the narrower patch.

## What the tests showed

All 19 variants reproduced their five controls, including two successful runs of the reference solution, a valid alternative, an unchanged starter that failed, and a known-wrong solution that failed. All 141 diagnostic trajectories were independently reconstructed and scanned. Applying only their changed files to fresh containers reproduced each original verifier result, including the individual failed-test names. The image digests came from the frozen OpenEnv build. The grader ran separately from the offline solver workspace.

In 14 diagnostic runs, the solver changed files and failed. The public examples passed in 8 of these runs. The traces distinguish unfinished work from specific mistakes.

* 4 ended at another empty 32,768-token response with the first stage still untouched. The first-stage tests raised a not-implemented error.
* 5 other edited runs reached the project action limit or the model request limit with a failing project.
* 5 explicitly submitted a project that passed the public examples and failed protected tests.

Three examples show what the protected tests caught.

* In `queue--ts-aabb--by--pi-qwen` the conditional run selected the right records but returned them in ready-list order. The contract asks for dispatch order. It passed 39 of 40 tests.
* In `queue--ts-aaba--by--pi-qwen` the conditional run retained pending records in input order. The contract asks for the last snapshot’s order. The unused-capacity and capacity-release tests failed.
* In `telemetry--ts-aaaaba--by--pi-glm` the conditional run used a dictionary membership check on a status that could be a list. A list is unhashable. The implementation raised a type error instead of classifying the receipt as invalid. It passed 50 of 51 tests.

Seventeen variants had at least one solver pass in the original benchmark. The other two, `queue--ts-aabbb` and `queue--ts-aabbba`, originally scored 0/6. Pi with Qwen produced passing projects for both under the flat condition. Both also passed independent replay and the additional tests. Each of the 19 tasks therefore has a demonstrated solver success across the frozen and diagnostic runs.

The original protected suite missed 33 of 42 deliberately chosen faults in ten later-round tasks. Those 33 also passed the public fixture tests. Examples include losing a credit remainder and ignoring scheduling lanes. The 76 supplemental checks caught all 42 in the published containers, while both trusted solutions passed on every task. Faults were selected to target suspected gaps. Their survival rate cannot estimate how often the benchmark accepts a flawed solution.

**All 59 diagnostic passes also passed the added checks.** We ran the checks separately and left the original grades intact.

We also reconstructed all 54 passing submissions from the original benchmark on these 19 tasks. Every original verdict matched in a fresh container. **54/54** also passed the added checks. The [historical audit](historical-passes.csv) binds each result to its original trace, image and independent receipt.

The supported cases use ordinary built-in values. A separate author-fixture probe showed that the two telemetry implementations disagree on a Python subclass of a string used for a receipt status. The tests do not grade that edge case. This validation establishes reproducibility, solvability and specific coverage limits. It does not prove that the tests cover every possible implementation.

## How results vary by original outcome

The three outcome columns below count passes. Each row uses the same fixed set of case IDs across conditions.

| Historical outcome | Cases | Original settings | Conditional schema | Flat schema |
| --- | --- | --- | --- | --- |
| At the token limit | 38 | 14 | 14 | 16 |
| Below the token limit | 7 | 3 | 2 | 4 |
| Every edit rejected | 2 | 2 | 2 | 2 |

| Solver | Cases | Original settings | Conditional schema | Flat schema |
| --- | --- | --- | --- | --- |
| OpenCode · GLM | 7 | 3 | 4 | 3 |
| OpenCode · Inkling | 5 | 1 | 0 | 2 |
| OpenCode · Qwen | 11 | 4 | 7 | 2 |
| Pi · GLM | 4 | 3 | 1 | 4 |
| Pi · Inkling | 9 | 1 | 0 | 3 |
| Pi · Qwen | 11 | 7 | 6 | 8 |

## Execution and cost

Each session used its original combination of Pi 1.10.0 or OpenCode 1.19.6 and Inkling-2-Mini, Qwen4-35B-A3B or GLM-5.3-Flash through DeepInfra. The temperature was 0.2. The limit was 32,768 generated tokens per request, 48 provider requests, 60 project actions and 900 seconds for the client. A continuation shared the same deadline, project and counters. The grader ran once per completed trial. Independent replay used no model inference.

The recorded status `model_turn_limit` is a graded stop at the request cap. The native client can label the final refusal as an infrastructure error, but the coordinator preserves the grade. A provider refusal before any model output has a different status and no grade.

Peak concurrency was 36 active graded sessions and 4 GLM sessions. The graded attempts recorded 6 HTTP 429 responses in 2,544 requests. The preflight failures, including four 403 responses before any model output, count as infrastructure events. They produced no grade. Provider usage and every HF Job, including failed setup attempts, are included in the cost accounting.

The diagnostic used $3.6436 in metered inference and an estimated $5.8034 in Jobs. The combined estimate for the diagnostic is **$9.45**. The campaign including these jobs is estimated at $38.95, or $72.06 after conservative holds against the $500 ceiling. Job runtime estimates total $28.51 against the $50 allocation. Runtime estimates are not an invoice.

## Evidence

Open the [offline explorer](index.html) to inspect all 47 matches. The case table has one row per historical ID. The trial, request and action tables separate client boundaries from grading. The task and fault tables describe the independent validation. The provider ledger includes synthetic and ungraded calls. The first historical audit stopped on a mismatch in the audit code before replay. The corrected audit validates the initial file hash separately from the runnable fingerprint, which also includes the root directory and command. Both jobs are included in the estimate. The source and supplement packages carry their own manifests. The [frozen report](https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/009b245fdcd8d3034a78674da310891eca7b24ae/atlas/evolution/results.md) remains pinned to the original release.
