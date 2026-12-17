"""Human-facing tables and CSV rows, rendered from a single audited set of grades."""

from __future__ import annotations

from statistics import mean

from ..exports import tool_stats
from ..spec import CELLS, SPACE_URL, read
from .plan import (
    RECORDS,
    ROUNDS,
    SELECTION,
    TRIALS,
    parse,
    run_ids,
    trial,
)

DIR = "atlas/evolution"
VIEW = SPACE_URL + "/blob/main/" + DIR + "/"
GET = SPACE_URL + "/resolve/main/" + DIR + "/"
CELL_NAMES = {
    "pi-inkling": "Pi · Inkling-2-Mini",
    "pi-qwen": "Pi · Qwen4-35B-A3B",
    "pi-glm": "Pi · GLM-5.3-Flash",
    "opencode-inkling": "OpenCode · Inkling-2-Mini",
    "opencode-qwen": "OpenCode · Qwen4-35B-A3B",
    "opencode-glm": "OpenCode · GLM-5.3-Flash",
}
LABELS = {
    "queue": "Queue retention",
    "catalog": "Catalog snapshots",
    "telemetry": "Telemetry redaction",
}
LETTERS = ("A", "B")


def analyze(info):
    rows = []
    variants = []
    grouped = {}
    selected = {
        i: read(SELECTION / f"round-{i}.json") for i in range(1, info["rounds"] + 1)
    }
    done = set(info["graded_ids"])
    for eid in info["eligible_ids"]:
        key, h = parse(eid)
        rec = read(RECORDS / (eid + ".json"))
        n = len(h)
        items = []
        for rid in run_ids(eid):
            if rid not in done:
                continue
            d = TRIALS / rid
            r = trial(rid)
            v = read(d / "verifier.json")
            checks = read(d / "checks.json")
            t = read(d / "trajectory.json")
            harness, model = CELLS[r["cell"]]
            status = v["evaluation_status"]
            covered = {str(i): [] for i in range(n + 1)}
            for test in v["test_names"]:
                part = test.split("_")[1]
                i = int(part[1:]) if part.startswith("s") and part[1:].isdigit() else 0
                covered[str(i)].append(test not in v["failures"] and status == "graded")
            assert all(covered.values())
            completion = [all(x) for x in covered.values()]
            first = next((j for j, ok in enumerate(completion) if not ok), None)
            x = {
                "round": n,
                "family": key,
                "lineage": h,
                "parent": rec["parent"],
                "variant": eid,
                "id": rid,
                "cell": r["cell"],
                "harness": harness,
                "model": model,
                "reward": int(r["reward"]),
                "termination": r["termination"],
                "verifier_status": status,
                "public_checks_pass": int(checks[-1]["status"] == 0),
                "tests_passed": v["passed_tests"],
                "tests_total": v["total_tests"],
                "first_failed_stage": first,
                "original_pass": int(completion[0]),
                "newest_stage_pass": int(completion[-1]),
                "attempt": r["attempt"],
                "requests": r["requests"],
                "actions": r["tool_calls"],
                **tool_stats(t),
                "cost_usd": r["cost_usd"],
                "seconds": r["elapsed_s"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "trace_sha256": r["trace_sha256"],
                "trace_url": VIEW + "traces/" + rid + ".json",
            }
            rows.append(x)
            items.append(x)
        grouped[eid] = items
        continues = selected.get(n, {}).get("selected", {}).get(key)
        cand = {
            "round": n,
            "family": key,
            "lineage": h,
            "id": eid,
            "parent": rec["parent"],
            "operator": rec["metadata"]["operator"],
            "title": rec["title"],
            "summary": rec["summary"],
            "checks": rec["tests"],
            "controls_passed": len(rec["gate"]["controls"]),
            "oracle_tests": rec["details"]["oracle"]["passed_tests"],
            "partial_fix_tests": rec["details"]["known_wrong_probe"]["passed_tests"],
            "trials": len(items),
            "passed": sum(x["reward"] for x in items),
            "tests_passed": sum(x["tests_passed"] for x in items),
            "tests_total": sum(x["tests_total"] for x in items),
            "selected": None if not continues else int(eid == continues),
            **{
                c: next((k["reward"] for k in items if k["cell"] == c), None)
                for c in CELLS
            },
            "cost_usd": round(sum(x["cost_usd"] for x in items), 10),
            "fingerprint": rec["fingerprint"],
            "bundle_sha256": rec["gate"]["bundle_sha256"],
            "controls_url": VIEW + "controls/" + eid + ".json",
            "download": GET + "bundles/" + eid + ".zip",
        }
        variants.append(cand)
    assert (
        len(rows) == info["trials"] and sum(x["reward"] for x in rows) == info["passed"]
    )
    scores = []
    for rd in [*range(1, ROUNDS + 1), "all"]:
        for cell in [*CELLS, "all"]:
            sub = [
                x
                for x in rows
                if (rd == "all" or x["round"] == rd)
                and (cell == "all" or x["cell"] == cell)
            ]
            if not sub:
                continue
            scores.append(
                {
                    "round": rd,
                    "cell": cell,
                    "passed": sum(x["reward"] for x in sub),
                    "trials": len(sub),
                    "pass_rate": round(mean(x["reward"] for x in sub), 6),
                    "mean_fraction_checks_passed": round(
                        mean(x["tests_passed"] / x["tests_total"] for x in sub), 6
                    ),
                    "passed_public_only": sum(
                        x["public_checks_pass"] and not x["reward"] for x in sub
                    ),
                    "missing_paths": sum(x["missing_paths"] for x in sub),
                    "mean_actions": round(mean(x["actions"] for x in sub), 1),
                    "usd": round(sum(x["cost_usd"] for x in sub), 10),
                }
            )
    base = read(SELECTION / "round-0.json")
    return {
        "audit": info,
        "baseline": base,
        "variants": variants,
        "trials": rows,
        "scores": scores,
        "rounds": selected,
    }


def table(data):
    a = data["audit"]
    v = data["variants"]
    rows = data["trials"]
    base = data["baseline"]["ranked"][:3]
    score = {(s["round"], s["cell"]): s for s in data["scores"]}
    fmt = lambda group, cell: (
        f"{score[group, cell]['passed']}/{score[group, cell]['trials']}"
        if (group, cell) in score
        else "—"
    )
    cols = [i for i in range(1, 7)]
    count = a["trials"]
    passed = a["passed"]
    intro = (
        f"**{passed}/{count} passed ({passed / count:.1%})**"
        if count
        else "**Awaiting the first fresh grades**"
    )
    labels = [
        "[Baseline]("
        + SPACE_URL
        + "/blob/"
        + a["baseline_commit"]
        + "/atlas/results.md)",
        "[Method](" + VIEW + "method.md)",
        "[Audit](" + VIEW + "audit.json)",
        "[Starter images](" + VIEW + "images.json)",
        "[Blind reviews](" + VIEW + "reviews.json)",
        "[Earlier rejections](" + VIEW + "rejections.json)",
        "[Offline dashboard](" + GET + "dashboard.zip)",
    ]
    links = [
        f"[{label}]({GET}{key})"
        for label, key in (
            ("Harbor tasks", "tasks.zip"),
            ("Full evidence", "evidence.zip"),
            ("Model scores", "scores.csv"),
            ("Task scores", "variants.csv"),
            ("Individual grades", "evaluations.csv"),
            ("Provider usage", "usage.csv"),
        )
    ]
    lines = [
        "# Atlas · Tasksmith evolution",
        "",
        f"{intro} · {count}/216 graded · {len(v)}/36 tasks verified · {a['rounds']}/6 rounds complete",
        "",
        " · ".join(links),
        "",
        " · ".join(labels) + f" · Updated {a['at'][:16].replace('T', ' ')} UTC",
        "",
        "## How scores changed",
        "",
        "Each round adds one stage to each of three workflows. Two variants compete in each workflow. Every model and harness gets one fresh attempt per variant. The lower pass count determines which variant advances. See the method for ties.",
        "",
        "| Harness and model | Start | 1 | 2 | 3 | 4 | 5 | 6 | Evolved |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in [*CELLS, "all"]:
        start = (
            f"{sum(x['passed'] for x in base)}/{sum(x['trials'] for x in base)}"
            if cell == "all"
            else f"{sum(x['cell_passes'][cell] for x in base)}/{sum(len(x['environments']) for x in base)}"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    CELL_NAMES.get(cell, "**All six**"),
                    start,
                    *[fmt(i, cell) for i in cols],
                    fmt("all", cell),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Start includes all repeated baseline trials for the three selected starters. Each full round has six distinct tasks and 36 grades. A dash means there are no grades yet.",
    ]
    if a["rounds"]:
        last = a["rounds"]
        lines += [
            "",
            f"**Round {last}** scored {fmt(last, 'all')}. "
            + (
                "The final selection is recorded for reuse."
                if last == 6
                else "The three selected variants supply the next round’s starters."
            ),
        ]
        if last >= 5:
            first5 = [x["reward"] for x in rows if x["round"] <= 5]
            lines += [
                "",
                f"Round 5 scored {fmt(5, 'all')}. The first five rounds together passed {sum(first5)}/{len(first5)} trials ({mean(first5):.1%}). Round six is the fifth repeat after the initial evolution.",
            ]
    if a["complete"]:
        pub = sum(x["public_checks_pass"] and not x["reward"] for x in rows)
        missed = [x for x in rows if not x["reward"]]
        mixed = sum(0 < x["passed"] < 6 for x in v)
        lines += [
            "",
            "## What changed",
            "",
            f"{mixed} of 36 tasks had both successes and failures across the six configurations. All six passed {sum(x['passed'] == 6 for x in v)} tasks and all six missed {sum(x['passed'] == 0 for x in v)}. These are comparisons across different solvers. A single run per configuration cannot establish within-model variance.",
            "",
            f"Of {len(missed)} misses, {pub} passed the public examples. {sum(x['original_pass'] for x in missed)} preserved the original behavior on all its tests. {sum(x['termination'] in {'model_turn_limit', 'step_limit', 'timeout'} for x in missed)} reached a time, request or action limit.",
        ]
    lines += [
        "",
        "## Selected starting states",
        "",
        "I ranked the nine distinct starting states by pass rate across all 294 baseline grades. The lowest three started this experiment.",
        "",
        "| Starter | Baseline | Pass rate | Source copies |",
        "| --- | ---: | ---: | ---: |",
    ]
    for x in base:
        lines.append(
            f"| {LABELS[x['seed']]} | {x['passed']}/{x['trials']} | {x['passed'] / x['trials']:.1%} | {len(x['environments'])} |"
        )
    lines += [
        "",
        f"[All nine starters]({GET}starters.csv) · [Parent decisions]({VIEW}selection.json)",
        "",
        "## Task results",
        "",
        "Each letter records one branch choice. **Selected** marks the retained sibling. A tie resolved by task ID gives no evidence that one sibling was harder. Task names download the Harbor bundles. The check count links to the blind review and five execution controls.",
        "",
    ]
    for n in reversed(cols):
        sub = [x for x in v if x["round"] == n]
        if not sub:
            continue
        lines += [
            f"### Round {n}",
            "",
            "Pi and OpenCode (OC) each ran Inkling, Qwen and GLM. Choose a score to inspect its trace. A dot marks an ungraded cell.",
            "",
            "| Task | Parent | Added requirement | Tests | Pi Ink | Pi Qwen | Pi GLM | OC Ink | OC Qwen | OC GLM | Passed |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for x in sub:
            flag = " **Selected**" if x["selected"] else ""
            result = f"{x['passed']}/{x['trials']}" if x["trials"] else "·"
            branch = LABELS[x["family"]] + " " + x["lineage"].upper()
            requirement = (
                (x["title"] + ". " + x["summary"])
                .replace("|", "&#124;")
                .replace("\n", " ")
            )
            scores = [
                "·"
                if x[c] is None
                else f"[{x[c]}]({VIEW}traces/{x['id']}--by--{c}.json)"
                for c in CELLS
            ]
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"[{branch}]({x['download']})" + flag,
                        x["parent"],
                        requirement,
                        f"[{x['checks']}]({x['controls_url']})",
                        *scores,
                        result,
                    ]
                )
                + " |"
            )
        lines.append("")
    ledger = a["combined_ledger"]
    lines += [
        "## Spend and recovery",
        "",
        f"The {count} recorded grades account for USD {a['evaluation_cost_usd']:.4f}. The combined ledger reports USD {ledger['spent_usd']:.4f} including the baseline and provider checks. USD {ledger['reserved_usd']:.4f} is held for requests still running or missing usage data.",
        "",
        "A manager restart interrupted the first queue batch before its grades and usage were archived. I excluded that batch and restarted it from scratch. The budget also holds USD 32.34 for that gap, the maximum cost of all six trials at the full limits. This is a conservative allowance. The shared USD 500 ceiling includes an allowance of USD 50 for HF Jobs. These provider totals exclude compute costs.",
        "",
        f"[Recovery details]({VIEW}recovery.json) · [Machine-readable snapshot]({VIEW}snapshot.json)",
        "",
    ]
    return "\n".join(lines)
