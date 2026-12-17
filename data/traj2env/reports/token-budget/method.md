# How the token budget comparison works

The earlier experiment found that several agents used all 32,768 tokens in a response before they edited a file. This rerun asks whether the harder versions still reduce the pass rate when an agent can generate twice as much in one response.

## Which runs count?

The [published snapshot](https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/f0d409a56de7d4557dc4c9aa646f61afdece18be/atlas/evolution/snapshot.json) provided the selection rule. Nine tasks each had at least one pass and one failure among six configurations. They cover queues, catalogs and telemetry, with three related tasks per family. Selection stayed fixed even if a task later got six passes or six failures.

Each task has five versions. An agent repairs an incomplete Python project and earns one point if the final files pass every hidden test. It earns zero otherwise. The original keeps its instructions, files and tests. Each modified version adds a function that uses the preceding stage, two public examples and 16 graded cases. Table 1-1 lists the changes. The combined version applies all three to the same function.

| Family | Dependent steps | Stricter constraints | Web sources and packages |
| --- | --- | --- | --- |
| Queue | Compute retry times per queue, merge candidates and track worker availability. | Apply expiry, deadline and quota checks in order. | Convert [Go-style durations](https://pkg.go.dev/time#ParseDuration) with [durationpy 0.10](https://pypi.org/project/durationpy/0.10/). |
| Catalog | Schedule tickets in waves after dependencies finish. | Enforce a unit budget and one slot per team in each wave. | Choose a release under a version ceiling using [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html) and [semver 3.0.4](https://pypi.org/project/semver/3.0.4/). |
| Telemetry | Pack events into frames by destination and tenant, then interleave frames. | Track remaining bytes per destination and reserve space by priority. | Resolve tenant IDs in nested data using [RFC 6901](https://www.rfc-editor.org/rfc/rfc6901.html) and [jsonpointer 3.0.0](https://pypi.org/project/jsonpointer/3.0.0/). |

*Table 1-1. The source notes, dependency code and licenses were frozen before the earlier study and reused unchanged. The solver works offline and may implement equivalent behavior without importing the package.*

## What changed in this rerun?

Every task version gets the same six configurations. Pi 1.10.0 and OpenCode 1.19.6 each run Inkling-2-Mini, Qwen4-35B-A3B and GLM-5.3-Flash through Hugging Face Inference Providers on DeepInfra.

Each configuration gets a fresh trial at 32,768 tokens per response and another at 65,536. An agent can make multiple requests, so its total output can exceed either limit. Both groups use the same 131,072-token context setting, temperature of 0.2, 48 model requests, 60 project actions and 900 seconds of agent time. Automatic context compaction stays off.

The schedule preserves the earlier task and configuration order. It places each pair together and balances which cap is assigned first. Three configurations per version get each order. In 266 of the 270 pairs, the graded attempts overlapped in time. The median difference between start times was 4.1 seconds. Each attempt sampled new responses. The provider did not replay the same random choices with a longer cutoff.

## How to measure difficulty

For each version, divide the number of passes by 54. Each version has nine tasks and six configurations. Compare every modification with the original on the same task and configuration at the same cap.

1. Subtract the original pass rate from the modified pass rate at 32,768 tokens.
2. Repeat that subtraction at 65,536 tokens.
3. Subtract the first gap from the second. A positive change means the modification did better relative to the original at the higher cap. A negative change means it did worse.

A lost pass means the agent passed the original but failed the modified task. A gained pass means the reverse. The difference between gains and losses gives the net change. The earlier run provides a separate measure of how often the same setup changes outcome on a repeat. None of its grades count toward the new pass rates.

The two trials in a pair share the task, harness and model. Related tasks also share code. There is one trial per combination, so individual flips and small differences can reflect sampling variation. Comparing agents that edited files, generated long answers or avoided a limit is descriptive. These groups depend on what the agent did after assignment.

## What did the checks cover?

A trial counts once a verifier grades it, even when the agent stops before submitting. Only ungraded infrastructure failures are eligible for another attempt. The usage ledger retains the cost of every attempt. Response length and action diagnostics use the attempt that produced the grade. A missing usage report stays unknown. The ledger holds the full reservation for any unresolved charge.

The audit matched all 1,188 task files byte for byte with the earlier job. It checked the scheduled conditions, individual requests, submitted files, hidden tests and recorded grades. Offline replay reconstructed the final files and ran the tests again in fresh Linux containers. Each passing modified solution also faced 64 previously sealed input variations. These checks left the primary reward unchanged.

A separate check uses request timestamps and the recorded edits. At the higher limit, it grades the files that existed immediately before the first request that generated more than 32,768 tokens. At the lower limit, it uses the first request that reached 32,768 tokens. Comparing that grade with the final grade shows how many solutions became correct after that point. A shorter response could have led to different actions, so this check cannot establish what the same agent would have done with less room.

The earlier task review flagged the retry order for one web-based queue task. Two implementations and a separate calculation agreed with the grader. The sensitivity check drops that parent and all its versions, leaving 48 trials per version at each cap.

All four modifications share the added function and tests. This design measures each complete version. It cannot separate that shared work from the new rule or identify every interaction between rules. The experiment measures success under fixed evaluation budgets. No model weights changed.

