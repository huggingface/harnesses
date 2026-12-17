"""The Files tab stays readable if an embedded private Space cannot authenticate."""

from statistics import median

from .exports import results
from .spec import SPACE_URL


def report(data):
    title = {"pi": "Pi", "opencode": "OpenCode"}
    labels = {
        c["id"]: f"{title[c['harness']]} / {c['model'].split('/')[-1]}"
        for c in data["cells"]
    }

    def completed(name):
        return [r for r in data[name] if r["status"] == "done"]

    def total(name):
        return f"{len(completed(name))} / {len(data[name])}"

    def score(trials):
        return (
            f"{sum(r['reward'] == 1 for r in trials)} / {len(trials)}"
            if trials
            else "—"
        )

    gen = completed("generation")
    ev = completed("evaluation")
    envs = completed("environments")
    restarted = [
        r
        for r in [*data["generation"], *data["evaluation"]]
        if r.get("interruption_url")
    ]
    attempts_note = ""
    if restarted:
        attempts_note = (
            "Provider interruptions ended the following attempts before grading. Fresh attempts have separate traces. Usage includes every attempt. "
            + ", ".join(f"[{r['id']}]({r['interruption_url']})" for r in restarted)
        )
    limited = [r for r in [*gen, *ev] if r.get("rate_limits")]
    rate_note = (
        f"{sum(r['rate_limits'] for r in limited)} provider rate limits affected {len(limited)} graded attempts. Retries use request slots. Search for ‘rate limit’ in the dashboard to inspect them."
        if limited
        else ""
    )
    files = SPACE_URL + "/blob/main/atlas/"
    direct = SPACE_URL + "/resolve/main/atlas/"
    exports = " · ".join(
        f"[{title} CSV]({direct}{name}.csv)"
        for name, title in (
            ("scores", "Scores"),
            ("usage", "Provider usage"),
            ("generation", "Agent runs"),
            ("environments", "Environments"),
            ("evaluation", "Evaluations"),
        )
    )
    if data.get("tasks_url"):
        exports += " · [All Harbor tasks](" + data["tasks_url"] + ")"
    if data.get("report_url"):
        exports += (
            " · [Full offline report]("
            + data["report_url"]
            + ") · [Audit]("
            + data["audit_url"]
            + ")"
        )
    cost_note = f"Reported inference cost is ${data['spent_usd']:.4f} against a ${data['budget_usd']:,} ceiling, including calibration and provider checks."
    if data.get("unreported_usd"):
        n = data["unreported_calls"]
        cost_note += f" The ledger holds another ${data['unreported_usd']:.4f} for {n} {'request' if n == 1 else 'requests'} without a usage report. This is a conservative allowance."
    highlights = []
    if data.get("audit_url"):
        _, stats = results(data)
        graded = [r for r in stats if r["stage"] == "evaluation"]
        missing = [r for r in ev if r.get("missing_paths")]
        misses = [r for r in ev if r["reward"] == 0]
        limited_count = sum(r["termination"] == "model_turn_limit" for r in misses)
        steps = sum(r["termination"] == "step_limit" for r in misses)
        model_map = {r["id"]: r["model"].split("/")[-1] for r in data["cells"]}
        models = sorted({model_map[r["cell"]] for r in misses})
        reference = sum(r["provenance"] == "reference_continuation" for r in envs)
        solved = sum(r["provenance"] == "agent_repair" for r in envs)
        orig = sum(r["provenance"] == "original" for r in envs)
        starters = len({r["fingerprint"] for r in envs})
        highlights.extend(
            [
                "## Findings",
                "",
                f"Fresh solvers passed **{sum(r['reward'] == 1 for r in ev)} of {len(ev)} attempts ({sum(r['reward'] for r in ev) / len(ev):.1%})**. The archive contains {orig} original tasks, {solved} direct agent repairs and {reference} reference continuations.",
                "",
                f"The {len(envs)} environments cover **{starters} distinct starting states** from {len(data['seeds'])} source problems. The raw score counts each attempt. The weighted score first averages each starter’s repeats and then weights those averages equally. The experiment is too small for a general model ranking.",
                "",
                "| Harness and model | Passes | Raw | Equal weight per starter | Evaluation cost |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in graded:
            highlights.append(
                f"| {labels[r['cell']]} | {r['passed']} / {r['graded']} | {r['raw_pass_rate']:.1%} | {r['starter_weighted_pass_rate']:.1%} | ${r['cost_usd']:.4f} |"
            )
        if (
            misses
            and len(models) == 1
            and all(r.get("missing_paths") for r in misses)
            and len(misses) == limited_count + steps
        ):
            highlights.extend(
                [
                    "",
                    f"**All {len(misses)} unsolved attempts used {models[0]}.** Each included missing file paths, with a median of {median(r['missing_paths'] for r in misses):g} omissions per unsolved attempt. The request limit ended {limited_count} attempts and the action limit ended {steps}. Another {sum(r['reward'] == 1 for r in missing)} attempts recovered after a missing path and passed. These results measure performance with the shared project tool and its argument schema.",
                ]
            )
        highlights.append("")
    text = [
        "# Atlas repair benchmark",
        "",
        f"Updated {data['updated_at'][:16].replace('T', ' ')} UTC · [Interactive dashboard]({SPACE_URL}) · [Download offline dashboard]({SPACE_URL}/resolve/main/atlas/dashboard.zip) · [Method]({files}method.md) · [Data]({files}snapshot.json)",
        "",
        exports,
        "",
        "| Stage | Finished | Outcome |",
        "| --- | ---: | ---: |",
        f"| Agent runs | {total('generation')} | {score(gen)} |",
        f"| Verified environments | {total('environments')} | {len({r['fingerprint'] for r in envs})} distinct starting states |",
        f"| Fresh evaluations | {total('evaluation')} | {score(ev)} |",
        "",
        *highlights,
        "## Cost and interruptions",
        "",
        cost_note,
        "",
        rate_note,
        "",
        attempts_note,
        "",
        "## Passes per graded attempt",
        "",
        "These are raw counts. Repeated starting states count each time. The dashboard also reports results weighted equally by distinct starting state. A dash means no graded attempts yet.",
        "",
        "| Harness and model | Agent runs | Original environments | Derived environments | All evaluations |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for k, label in labels.items():
        g = [r for r in gen if r["cell"] == k]
        e = [r for r in ev if r["cell"] == k]
        orig = [r for r in e if r["env"].endswith("--original")]
        der = [r for r in e if not r["env"].endswith("--original")]
        text.append(
            f"| {label} | {score(g)} | {score(orig)} | {score(der)} | {score(e)} |"
        )
    text += [
        "",
        "## Results by task",
        "",
        "| Task | Agent runs | Verified environments | Evaluations |",
        "| --- | ---: | ---: | ---: |",
    ]
    for seed in data["seeds"]:
        k = seed["id"]
        text.append(
            f"| [{seed['title']}]({seed['url']}) | {score([r for r in gen if r['seed'] == k])} | {sum(r['seed'] == k for r in envs)} / 7 | {score([r for r in ev if r['seed'] == k])} |"
        )
    text += [
        "",
        "## Source agent and fresh solver",
        "",
        "Each row groups environments by the agent that generated the source traces. Columns identify fresh solvers. Fractions show passes per grade. A reference continuation stays with its source agent, and its original zero score stays in the agent run table.",
        "",
        "| Source | Reference continuations | Pi Inkling | Pi Qwen | Pi GLM | OpenCode Inkling | OpenCode Qwen | OpenCode GLM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for producer, name in [(None, "Original traces"), *labels.items()]:
        cohort = {e["id"] for e in envs if e["cell"] == producer}
        references = sum(
            e.get("provenance") == "reference_continuation"
            for e in envs
            if e["id"] in cohort
        )
        counts = [
            score([r for r in ev if r["cell"] == k and r["env"] in cohort])
            for k in labels
        ]
        text.append("| " + " | ".join([name, str(references), *counts]) + " |")
    text += [
        "",
        "## Tool use in fresh evaluations",
        "",
        "A missing path is a rejected read, edit or write without a file path. An attempt may recover and pass. The counts describe the shared tool interface and do not isolate a model’s coding ability.",
        "",
        "| Harness and model | Graded | Passed | Attempts missing a path | Unsolved with a missing path | Rate-limited attempts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell, label in labels.items():
        records = [r for r in ev if r["cell"] == cell]
        missing = [r for r in records if r.get("missing_paths")]
        text.append(
            f"| {label} | {len(records)} | {sum(x['reward'] == 1 for x in records)} | {len(missing)} | {sum(x['reward'] == 0 for x in missing)} | {sum(bool(x.get('rate_limits')) for x in records)} |"
        )
    text += [
        "",
        "## Evidence by environment",
        "",
        "Each row links to the task bundle and control results. Each score links to the fresh verifier report.",
        "",
        "| Task | Source | Controls | Pi Inkling | Pi Qwen | Pi GLM | OpenCode Inkling | OpenCode Qwen | OpenCode GLM |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    trials = {(r["env"], r["cell"]): r for r in ev}
    for env in envs:
        k = env["id"]
        origin = env["cell"] or "original"
        if env.get("provenance") == "reference_continuation":
            origin += " (reference continuation)"
        cols = [
            f"[{env['seed']}]({env['url']})",
            origin,
            f"[Verified]({env['verifier_url']})",
        ]
        for cell in labels:
            r = trials.get((k, cell))
            cols.append(f"[{int(r['reward'])}]({r['verifier_url']})" if r else "—")
        text.append("| " + " | ".join(cols) + " |")
    return "\n".join(text) + "\n"
