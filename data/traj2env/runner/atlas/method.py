"""Document the frozen protocol and preserve calibration separately."""

from .spec import BASE_URL, CELLS, DASHBOARD_URL, REV, ROOT, SPACE_URL, read


def method():
    pilot = []
    for cell, (h, m) in CELLS.items():
        run = "template--" + cell
        p = ROOT / "pilot" / run / "record.json"
        if not p.exists():
            continue
        trial = read(p)
        url = SPACE_URL + "/blob/main/atlas/pilot/" + run
        note = (
            "Reached 8,192 tokens before editing"
            if cell.endswith("-glm")
            else "Submitted"
        )
        pilot.append(
            f"| {h} | {m} | {int(trial['reward'])} | {note} | [Trace]({url}.json) · [Verdict]({url}-verifier.json) |"
        )
    return (
        f"""# Atlas repair benchmark

[Open the private dashboard]({DASHBOARD_URL}) · [Read the table in the Files tab]({SPACE_URL}/blob/main/atlas/results.md) · [Offline dashboard ZIP]({SPACE_URL}/resolve/main/atlas/dashboard.zip) · [Pinned sources]({BASE_URL}/tree/{REV}/trajectories) · [Download the results table]({SPACE_URL}/resolve/main/atlas/snapshot.json)

## What a score means

Each cell pairs one coding harness with one model. Six cells independently attempt each of seven Python repairs. The grading stage starts fresh, with no previous conversation, proposed solution or verifier output. A score of 1 means the submitted code passed the separate Repo2RLEnv verifier. A score of 0 means that verifier rejected the submission. Service failures and missing environments stay out of the score denominator.

The dashboard groups identical starting files, test command and working directory by SHA-256. Each distinct starting point receives equal weight in the main comparison. The raw trial view preserves every individual repeat. Different fixes for an identical starter count as repeated observations of that problem. Seven original tasks are too few to establish a general ranking.

## How the environments are built

1. Pull the seven ATIF-v1.7 files at revision `{REV}` and validate them with Harbor and atif-scan. Run the [Repo2RLEnv repair pipeline](https://huggingface.github.io/Repo2RLEnv/pipelines/trajectory_to_env/) on each trace.
2. Start Pi 1.10.0 or OpenCode 1.19.6 in an empty home, with only the shared OpenEnv project tool. The tool exposes list, read, edit, write, test and submit. Project files and tests are visible. The model can edit existing Python sources. The grading scripts, the reference fix and the Hub credential are unavailable to the harness.
3. Record the exact project tool operations and test outcomes. File snapshots, preinstalled dependencies, automatic checks and any automatic submission have explicit provenance. The ATIF export omits hidden reasoning. A local acknowledgement after submission stops further paid calls.
4. Mine the last observed failure of the same check before a successful repair. Testing a partial fix can produce a new starting state. Every accepted task must reproduce its failure, pass the reference repair twice, score zero for leaving the starter alone and score zero for tampering with checks. The downloadable ZIP has a portable Dockerfile. The verification VM preinstalls Python 3.12.16, pytest 8.4.2, Git and tmux offline. The verification record includes all four control outcomes.
5. Grade all six solver cells on each accepted environment. Run tests in disposable offline Docker containers and grade the submitted source in a fresh container. The source-only transfer keeps the evaluator independent of the editing session. Each verdict has the number of previously failing tests fixed, retained passes and any regressions.

## Unsolved attempts

When a clean trace ends with a failing submission and contains no successful repair, the direct conversion returns `no_repair`. The original agent trace, verifier, and zero score are retained. To produce an environment from that specific failure, a separate **reference continuation** starts with the exact recorded steps. It appends only the changed source files from the pinned successful repair and a real offline test check. These extra steps have zero model calls and explicit provenance. The pipeline must reproduce the agent’s final files as the new starter and pass the four controls. The dashboard has separate filters for agent repairs and reference continuations.

If OpenCode stops repeated tool calls, the current files are graded once. For interrupted grading, the runner checks that the recorded writes and ATIF replay produce identical files before grading. The agent gets no extra turn. The environment records, run traces and verifier reports remain separate.

## Tool diagnostics

The shared project tool requires the operation name. Its schema makes the path optional because list, test and submit do not use a path. The instructions specify a path for read, edit and write. OpenEnv rejects a missing path for those operations and returns feedback. The diagnostic counts those observed rejections, including retries. A source write counts a successful edit or whole-file write. Provisioning, initial snapshots and reference changes are excluded. These metrics describe behavior under this particular schema.

## Run settings

All three models use the Hugging Face router pinned to DeepInfra with temperature 0.2 and a 32,768-token maximum for each model response. Each trial permits up to 48 provider requests, 60 project actions and 900 seconds of harness time. At the limit or a clean exit without a submit action, the runner grades the current files. Each harness keeps its native system prompt. This measures behavior with one controlled project tool, which may differ from a harness with unrestricted native tools.

Each provider request consumes one slot, including retries after a rate limit or transient service error. The per-trial CSVs report provider responses, HTTP 429 responses and other errors separately. A recorded request limit means the gateway exhausted its slots. A model can therefore receive fewer than 48 successful responses. The runner grades the files left at the limit.

An interrupted trial with no submission or verifier verdict can start a fresh attempt. The previous trace is linked as ungraded. The trial CSV records the attempt number. The `attempt_requests` column covers the scored attempt, while `requests`, costs and token counts include prior attempts for the same trial. A graded failure is never retried.

The [provider usage CSV]({SPACE_URL}/resolve/main/atlas/usage.csv) lists each provider response, the run it belongs to, token counts, cost in USD and remaining reservation. It excludes prompts and credentials. The spend figure includes provider probes, the calibration pilot, retries and the full matrix. It uses the cost returned by the provider when available and otherwise the reported input, cache and output token counts at the published rate. In-flight calls reserve their worst-case price against the $500 ceiling. Unreported usage keeps that reservation. No HF Jobs or GPUs are requested.

## Download and interpret results

[Scores CSV]({SPACE_URL}/resolve/main/atlas/scores.csv) · [Agent runs]({SPACE_URL}/resolve/main/atlas/generation.csv) · [Environments]({SPACE_URL}/resolve/main/atlas/environments.csv) · [Evaluations]({SPACE_URL}/resolve/main/atlas/evaluation.csv)

The score file includes the raw pass rate, equal weighting by distinct starting state, and a paired comparison restricted to environments with all six grades. The paired rate is blank until at least one environment is complete. Agent runs use the original starter for each seed. Timing and tool usage depend on the harness and local test load.

The generated Harbor bundles keep Repo2RLEnv's default generation label in `task.toml`. The four offline controls and fresh solver verdicts are recorded separately. “Verified” in the dashboard means all four checks succeeded. It does not certify any additional Repo2RLEnv quality profile.

## Calibration pilot

The six billing-card pilot trials used 8,192 tokens per response. Both GLM trials reached that cap before making an edit. All six pilot trials stay separate from the scored matrix. Every main cell, including the billing-card task, receives the same larger limit.

| Harness | Model | Reward | Outcome | Evidence |
|---|---|---:|---|---|
"""
        + "\n".join(pilot)
        + "\n"
    )
