"""Descriptive completion-length counts for an audited release. No raw text."""

from collections import Counter, defaultdict
from datetime import datetime

from atlas.spec import CELLS


LIMIT = 32768  # Solver proxy max_tokens per provider request.
COHORTS = ("at_limit", "below_limit", "missing")


def _count(value):
    # The release pipeline uses integers. Independent CSV readback uses strings.
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    if type(value) is not int or value < 0:
        raise ValueError("Invalid nonnegative count")
    return value


def _time(value):
    point = datetime.fromisoformat(value)
    if point.tzinfo is None:
        raise ValueError("Request timestamps must include a timezone")
    return point


def _responses(trial, calls):
    """Include prior attempts in totals. Only the last issued request is final."""
    if not calls or len(calls) != _count(trial["requests"]):
        raise ValueError("Incomplete request history")
    if "attempt_requests" in trial and not 0 < _count(trial["attempt_requests"]) <= len(
        calls
    ):
        raise ValueError("Final attempt has no matching requests")
    by_start = {}
    total = 0
    for call in calls:
        if call["model"] != trial["model"]:
            raise ValueError("Request model differs from graded model")
        stamp = _time(call["ts"])
        if stamp in by_start:
            raise ValueError("Duplicate or ambiguous request timestamp")
        status = str(call["status"])
        if (
            not call.get("finish")
            or status == "inflight"
            or _time(call["finish"]) < stamp
        ):
            raise ValueError("Unsettled or misordered request")
        raw = call["completion"]
        cohort = "missing"
        if raw not in (None, ""):
            tokens = _count(raw)
            if tokens > LIMIT or status != "200":
                raise ValueError("Invalid reported completion count")
            total += tokens
            cohort = "at_limit" if tokens == LIMIT else "below_limit"
        by_start[stamp] = (cohort, status == "200")
    if total != _count(trial["completion_tokens"]):
        raise ValueError("Completion token total disagrees with trial")
    return [by_start[t] for t in sorted(by_start)]


def _call_counts(calls):
    counts = Counter(k for k, _ in calls)
    return dict(
        requests=len(calls),
        http_200=sum(ok for _, ok in calls),
        reported=len(calls) - counts["missing"],
        **{name: counts[name] for name in COHORTS},
    )


def _summary(group):
    outcomes = {}
    for key in COHORTS:
        rows = [trial for trial, calls in group if calls[-1][0] == key]
        automatic = [t for t in rows if t["termination"] == "finished_without_submit"]
        outcomes[key] = dict(
            trials=len(rows),
            passed=sum(t["reward"] for t in rows),
            with_source_writes=sum(t["source_writes"] > 0 for t in rows),
            finished_without_submit=len(automatic),
            passed_without_submit=sum(t["reward"] for t in automatic),
        )
    final = [calls[-1] for _, calls in group]
    earlier = [call for _, calls in group for call in calls[:-1]]
    return dict(
        trials=len(group),
        passed=sum(t["reward"] for t, _ in group),
        all_calls=_call_counts(earlier + final),
        final_calls=_call_counts(final),
        non_final_calls=_call_counts(earlier),
        by_final=outcomes,
    )


def derive_limit_analysis(data, usage):
    """Join verified trials to actual ledger observations by unique run identity."""
    trials = data["trials"]
    audit = data["audit"]
    ids = {row["id"] for row in trials}
    if not trials or len(ids) != len(trials) or len(ids) != audit["trials"]:
        raise ValueError("Expected distinct graded trials")
    if "graded_ids" in audit and sorted(ids) != sorted(audit["graded_ids"]):
        raise ValueError("Trial identities differ from the audit")
    calls = defaultdict(list)
    status = Counter()
    for call in usage:
        if call["run"] not in ids:
            raise ValueError("Ungraded or unrelated request")
        calls[call["run"]].append(call)
        status[str(call["status"])] += 1
    if status != audit["evaluation_requests"]:
        raise ValueError("Request outcomes differ from the audit")
    paired = []
    groups = {key: defaultdict(list) for key in ("model", "cell", "round")}
    for trial in trials:
        cell = trial["cell"]
        if (
            cell not in CELLS
            or CELLS[cell][1] != trial["model"]
            or not trial["id"].endswith("--by--" + cell)
            or type(trial["reward"]) is not int
            or trial["reward"] not in (0, 1)
            or type(trial["source_writes"]) is not int
            or trial["source_writes"] < 0
        ):
            raise ValueError("Invalid graded trial")
        pair = (trial, _responses(trial, calls[trial["id"]]))
        paired.append(pair)
        for key, buckets in groups.items():
            buckets[str(trial[key])].append(pair)
    return dict(
        completion_limit=LIMIT,
        basis="Final means the last request started for a graded run. Earlier calls include previous attempts. Missing usage stays separate.",
        limitation="The ledger records token counts. It does not record the provider's stop reason or establish why a trial passed or failed.",
        overall=_summary(paired),
        **{
            "by_" + key: {
                name: _summary(group) for name, group in sorted(buckets.items())
            }
            for key, buckets in groups.items()
        },
    )


def describe_limit_analysis(info):
    """Render a compact Markdown section from counts, without trajectory content."""
    overall = info["overall"]
    limit = f"{info['completion_limit']:,}"
    lines = [
        "## Solver completion lengths",
        "",
        f"Each provider request allowed up to {limit} completion tokens. {info['basis']}",
        "",
        "| Requests | Total | HTTP 200 | Reported lengths | At limit | Below limit | Missing |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (
        ("all_calls", "All"),
        ("final_calls", "Final"),
        ("non_final_calls", "Earlier"),
    ):
        row = overall[key]
        lines.append(
            f"| {label} | {row['requests']} | {row['http_200']} | {row['reported']} | {row['at_limit']} | {row['below_limit']} | {row['missing']} |"
        )
    lines.extend(
        [
            "",
            "The final request groups each graded trial once. The last two columns count normal exits without an explicit submission. Exits at time, request or action limits are counted separately from normal exits. In all cases the verifier grades the saved files.",
            "",
            "| Final token count | Trials | Passed | Wrote source | Normal exit without submit | Passed after such an exit |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in zip(COHORTS, (limit, f"Below {limit}", "Missing"), strict=True):
        row = overall["by_final"][key]
        lines.append(
            f"| {label} | {row['trials']} | {row['passed']} | {row['with_source_writes']} | {row['finished_without_submit']} | {row['passed_without_submit']} |"
        )
    lines.extend(
        [
            "",
            "Each model entry gives passes over graded trials. A dash means no trials in that group.",
            "",
            "| Model | Final count at limit | Below limit | Missing |",
            "|---|---:|---:|---:|",
        ]
    )
    for model, group in info["by_model"].items():

        def ratio(key):
            row = group["by_final"][key]
            return f"{row['passed']}/{row['trials']}" if row["trials"] else "-"

        lines.append("| " + " | ".join([model, *map(ratio, COHORTS)]) + " |")
    return "\n".join([*lines, "", info["limitation"], ""])
