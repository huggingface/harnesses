"""Descriptive comparisons derived only from graded sessions and frozen decisions."""

from collections import Counter, defaultdict
from fractions import Fraction

from atlas.evolution.plan import FAMILIES, parse, score_key
from atlas.evolution.presentation import CELL_NAMES, GET, LABELS

CLASSES = ("pass", "original", "inherited", "newest_only", "invalid")


def classify(t):
    if t["verifier_status"] == "invalid_submission":
        assert t["reward"] == t["tests_passed"] == 0
        return "invalid"
    assert t["verifier_status"] == "graded"
    if t["reward"]:
        assert t["first_failed_stage"] is None and t["tests_passed"] == t["tests_total"]
        return "pass"
    first = t["first_failed_stage"]
    assert t["tests_passed"] < t["tests_total"] and 0 <= first <= t["round"]
    if first == 0:
        assert not t["original_pass"]
        return "original"
    assert t["original_pass"]
    if first == t["round"]:
        assert not t["newest_stage_pass"]
        return "newest_only"
    return "inherited"


def decisions(data):
    results = []
    for n, r in sorted(data["rounds"].items(), key=lambda kv: int(kv[0])):
        for family in FAMILIES:
            pair = [x for x in r["scores"] if parse(x["id"])[0] == family]
            assert len(pair) == 2 and len({x["parent"] for x in pair}) == 1
            keep, other = sorted(pair, key=score_key)
            assert (
                keep["id"] == r["selected"][family]
                and keep["trials"] == other["trials"] == 6
            )
            basis = (
                "pass_count"
                if keep["passed"] != other["passed"]
                else (
                    "check_fraction"
                    if Fraction(keep["checks_passed"], keep["checks_total"])
                    != Fraction(other["checks_passed"], other["checks_total"])
                    else "id_tie"
                )
            )
            results.append(
                {
                    "round": int(n),
                    "family": family,
                    "parent": keep["parent"],
                    "selected": keep["id"],
                    "sibling": other["id"],
                    "basis": basis,
                    "selected_passes": keep["passed"],
                    "other_passes": other["passed"],
                    "selected_checks_passed": keep["checks_passed"],
                    "selected_checks_total": keep["checks_total"],
                    "other_checks_passed": other["checks_passed"],
                    "other_checks_total": other["checks_total"],
                }
            )
    return results


def derive(data):
    trials = data["trials"]
    indexed = {(t["variant"], t["cell"]): t for t in trials}
    assert len(indexed) == len(trials)
    groups = defaultdict(list)
    comparisons = []
    for row in trials:
        row["first_miss_class"] = classify(row)
        for group, key in (
            ("round", row["round"]),
            ("solver", row["cell"]),
            ("family", row["family"]),
            ("total", "all"),
        ):
            groups[group, key].append(row)
        if row["round"] <= 1:
            continue
        parent = indexed[row["parent"], row["cell"]]
        assert parent["round"] + 1 == row["round"] and parent["family"] == row["family"]
        comparisons.append(
            {
                "round": row["round"],
                "family": row["family"],
                "cell": row["cell"],
                "parent": row["parent"],
                "child": row["variant"],
                "parent_grade": parent["reward"],
                "child_grade": row["reward"],
                "change": row["reward"] - parent["reward"],
                "child_first_miss": row["first_miss_class"],
            }
        )
    diagnostics = []
    for (group, key), rows in sorted(groups.items()):
        classes = Counter(row["first_miss_class"] for row in rows)
        misses = [x for x in rows if not x["reward"]]
        assert sum(classes.values()) == len(rows) and set(classes) <= set(CLASSES)
        diagnostics.append(
            {
                "group": group,
                "key": key,
                "grades": len(rows),
                **{k: classes[k] for k in CLASSES},
                "misses_without_source_writes": sum(x["source_writes"] == 0 for x in misses),
                "misses_normal_exit_without_submit": sum(
                    x["termination"] == "finished_without_submit" for x in misses
                ),
                "misses_passing_public": sum(x["public_checks_pass"] for x in misses),
                "misses_missing_path": sum(x["missing_paths"] > 0 for x in misses),
                "passes_missing_path": sum(
                    x["missing_paths"] > 0 and x["reward"] for x in rows
                ),
                "misses_reaching_limit": sum(
                    x["termination"] in {"model_turn_limit", "step_limit", "timeout"}
                    for x in misses
                ),
            }
        )
    out = {
        "diagnostics": diagnostics,
        "decisions": decisions(data),
        "comparisons": comparisons,
    }
    if data["audit"]["complete"]:
        assert len(out["decisions"]) == 18 and len(comparisons) == 180
    return out


def brief(info):
    totals = next(x for x in info["diagnostics"] if x["group"] == "total")
    missed = totals["grades"] - totals["pass"]
    lines = [
        "## Which requirements failed?",
        "",
        f"Of {missed} misses, **{totals['newest_only']} passed every inherited check and failed only the newest stage**. This count includes a trial only when its original tests and every earlier stage all passed.",
        "",
        "Each grade appears in one column. Original and earlier stage refer to the first failing group of protected tests. An invalid submission prevented the verifier from running the suite.",
        "",
        "| Group | Passed | Original | Earlier stage | Newest stage only | Invalid |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind in ("round", "family", "solver", "total"):
        for row in info["diagnostics"]:
            if row["group"] != kind:
                continue
            key = row["key"]
            label = CELL_NAMES.get(
                key, LABELS.get(key, "All trials" if key == "all" else f"Round {key}")
            )
            lines.append(
                "| " + " | ".join([label] + [str(row[x]) for x in CLASSES]) + " |"
            )
    lines += [
        "",
        f"Of {missed} misses, {totals['misses_without_source_writes']} recorded no accepted source writes and {totals['misses_normal_exit_without_submit']} ended normally without an explicit submission. The saved files were graded in either case.",
        "",
        f"Missing file paths appeared in {totals['misses_missing_path']} misses and {totals['passes_missing_path']} passes. {totals['misses_passing_public']} misses passed the public examples. These counts overlap.",
    ]
    decisions = info["decisions"]
    if decisions:
        counts = Counter(x["basis"] for x in decisions)
        lines += [
            "",
            "## Why each parent advanced",
            "",
            f"Pass counts decided {counts['pass_count']} of {len(decisions)} selections. The lower fraction of checks passed decided {counts['check_fraction']}. Task ID settled {counts['id_tie']} exact ties. An exact tie leaves the relative difficulty unresolved.",
            "",
            "| Round | Family | Selected | Other | Selection basis |",
            "| ---: | --- | --- | --- | --- |",
        ]
        labels = {
            "pass_count": "Pass count",
            "check_fraction": "Fraction of checks",
            "id_tie": "ID after exact tie",
        }
        for r in decisions:
            lines.append(
                f"| {r['round']} | {LABELS[r['family']]} | {parse(r['selected'])[1].upper()} ({r['selected_passes']}/6) | {parse(r['sibling'])[1].upper()} ({r['other_passes']}/6) | {labels[r['basis']]} |"
            )
    pairs = info["comparisons"]
    if pairs:
        changes = Counter(x["change"] for x in pairs)
        only = sum(
            x["change"] == -1 and x["child_first_miss"] == "newest_only" for x in pairs
        )
        lines += [
            "",
            "## Matched parent and child scores",
            "",
            f"From round two onward, each child shares a model and harness with a previously graded parent. Across {len(pairs)} such comparisons, {changes[-1]} changed from pass to miss, {changes[1]} from miss to pass, and {changes[0]} stayed the same. In {only} of the {changes[-1]} drops, the child passed every inherited test.",
            "",
            "A parent contributes to both children. These comparisons reuse selected parent grades, so they are dependent observations. Each child starts a fresh session.",
        ]
    links = [
        f"[{label}]({GET}{key}.csv)"
        for label, key in (
            ("Failure breakdown", "diagnostics"),
            ("Selections", "decisions"),
            ("Matched comparisons", "comparisons"),
        )
        if info[key]
    ]
    return "\n".join(lines + ["", " · ".join(links), ""])
