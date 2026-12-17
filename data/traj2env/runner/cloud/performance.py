"""Measure throughput from frozen grades, timed calls and qualified job receipts."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import UTC, datetime
from statistics import median

from atlas.evolution.judge_model import PROTOCOL, REVIEWER, WEIGHTS_REV, WEIGHTS_SHA
from atlas.evolution.plan import BASE, parse
from atlas.evolution.review import FINAL_PROTOCOL
from atlas.spec import digest, read
from cloud.solver_pool import TEMPORARY


def _time(value):
    point = datetime.fromisoformat(value)
    assert point.tzinfo is not None
    return point.astimezone(UTC)


def _utc(point):
    return point.isoformat().replace("+00:00", "Z") if point else None


def _median(values):
    seq = list(values)
    return round(median(seq), 3) if seq else None


def _peak(windows):
    # Half-open intervals. At coincident endpoints a finished trial frees its slot.
    changes = []
    for left, right in windows:
        if left is not None and right is not None and right > left:
            changes.extend(((left, 1), (right, -1)))
    current = peak = 0
    for _, delta in sorted(changes):
        current += delta
        peak = max(peak, current)
    return peak or None


def _provider(usage):
    status = Counter(str(x["status"]) for x in usage)
    durations = [
        (_time(r["finish"]) - _time(r["ts"])).total_seconds()
        for r in usage
        if str(r["status"]) == "200" and r.get("finish") and r.get("ts")
    ]
    return dict(
        requests=len(usage),
        http_429=status["429"],
        http_403=status["403"],
        fraction_429=round(status["429"] / len(usage), 6) if usage else None,
        transport_errors=status["transport_error"],
        http_5xx=sum(v for k, v in status.items() if k.startswith("5") and len(k) == 3),
        median_success_seconds=_median(s for s in durations if s >= 0),
    )


def _attempts(trials):
    """Count only independently identifiable failures before a retained grade."""
    known = missing = prior = 0
    for row in trials:
        rid = row["id"]
        for number in range(1, row.get("attempt", 1)):
            path = BASE / "runs" / rid / f"attempt-{number}" / "record.json"
            if not path.is_file():
                missing += 1
                continue
            earlier = read(path)
            if (
                earlier.get("id") != rid
                or earlier.get("attempt") != number
                or earlier.get("status") != "failed"
                or earlier.get("reward") is not None
                or (path.parent / "verifier.json").exists()
            ):
                missing += 1
                continue
            prior += 1
            reason = earlier.get("reason") or ""
            known += int(
                set(reason.split(",")) <= TEMPORARY
                or (
                    reason == "TimeoutExpired"
                    and earlier.get("requests") == 0
                    and earlier.get("cost_usd") == earlier.get("reserved_usd") == 0
                )
            )
    recorded = len(trials) + prior
    return dict(
        recorded=recorded,
        prior_failures=prior,
        missing_prior_records=missing,
        confirmed_infrastructure=known,
        fraction_infrastructure=round(known / recorded, 6) if recorded else None,
    )


def _calibration(key):
    # Same six input digests, pinned weights and outcome checks as the controller.
    from cloud.suite_review import check_record, confirm

    doc = read(BASE / "hardware" / (key + ".json"))
    assert digest(doc) == key and doc["slots"] == 6 and doc["reasoning_budget"] == 2048
    assert doc["weight_sha256"] == WEIGHTS_SHA and doc["weight_revision"] == WEIGHTS_REV
    match = re.fullmatch(r"offloaded (\d+)/(\d+) layers to GPU", doc["gpu"]["offload"])
    assert match and int(match[1]) > 0 and match[1] == match[2]
    cpu, expected = check_record()
    assert doc["baseline_sha256"] == digest(cpu) and confirm(doc) == expected

    def times(record):
        return {
            r["id"]: (
                r["preliminary"]["request_sha256"],
                round(
                    sum(r[step]["elapsed_sec"] for step in ("preliminary", "record")), 3
                ),
            )
            for r in record["fixtures"]
        }

    old, new = times(cpu), times(doc)
    assert len(old) == len(new) == 6 and {x: y[0] for x, y in old.items()} == {
        x: y[0] for x, y in new.items()
    }
    cpu_s = [v for _, v in old.values()]
    gpu_s = [v for _, v in new.values()]
    wall = doc["timing"]["parallel_gpu_wall_seconds"]
    assert math.isfinite(wall) and wall > 0
    return dict(
        sha256=key,
        source=doc["source"],
        gpu=doc["gpu"]["nvidia_smi"].split(",")[0],
        at=doc["at"],
        cpu_sum_s=round(sum(cpu_s), 3),
        cpu_median_s=_median(cpu_s),
        gpu_median_s=_median(gpu_s),
        gpu_wall_s=wall,
        batch_ratio=round(sum(cpu_s) / wall, 2),
        peak_requests=doc.get("peak_active_requests"),
    )


def _jobs():
    hardware = {}
    jobs = []
    for path in sorted((BASE / "performance").glob("*.json")):
        record = read(path)
        assert digest(record) == path.stem
        key = record["calibration"]
        assert re.fullmatch("[a-f0-9]{64}", key)
        if key not in hardware:
            hardware[key] = _calibration(key)
        assert record["source"] == hardware[key]["source"]
        start, end = _time(record["started"]), _time(record["finished"])
        assert _time(hardware[key]["at"]) <= start <= end
        for item in record["admissions"]:
            assert start <= _time(item["started"]) <= _time(item["finished"]) <= end
        observed = [
            r["reviewers"] for r in record["samples"] if r.get("reviewers") is not None
        ]
        assert all(0 <= n <= 6 for n in observed)
        assert max(observed, default=0) == record["peak_reviewers"]
        jobs.append(record)
    return jobs, sorted(hardware.values(), key=lambda x: x["at"])


def _review_pairs(eid, windows):
    """Count each completed two-pass review once, including rejected tasks."""
    folder = BASE / "reviews" / eid
    pairs = []
    for path in sorted(folder.glob("*.json")):
        final = read(path)
        if final.get("protocol") != FINAL_PROTOCOL or not final.get("draft_sha256"):
            continue
        key = final["draft_sha256"]
        assert re.fullmatch("[0-9a-f]{64}", key)
        draft_path = folder / (key + ".json")
        if not draft_path.is_file():
            continue
        draft = read(draft_path)
        assert draft["request_sha256"] == key and final["request_sha256"] == path.stem
        if draft.get("protocol") != PROTOCOL or any(
            x.get("reviewer") != REVIEWER
            or x.get("weight_revision") != WEIGHTS_REV
            or x.get("weight_sha256") != WEIGHTS_SHA
            or not x.get("elapsed_sec")
            for x in (draft, final)
        ):
            continue
        calibration = final.get("gpu_calibration_sha256")
        elapsed = round(draft["elapsed_sec"] + final["elapsed_sec"], 3)
        assert math.isfinite(elapsed) and elapsed > 0
        if (
            not calibration
            and not draft.get("gpu_calibration_sha256")
            and len(parse(eid)[1]) == 2
        ):
            pairs.append({"engine": "cpu_round_2", "seconds": elapsed})
        elif calibration and calibration == draft.get("gpu_calibration_sha256"):
            first, last = _time(draft["started_at"]), _time(final["completed_at"])
            assert (
                first
                <= _time(draft["completed_at"])
                <= _time(final["started_at"])
                <= last
            )
            for window in windows:
                if window["calibration"] != calibration:
                    continue
                invocation = next(
                    (
                        v
                        for v in window["admissions"]
                        if v["task"] == eid
                        and _time(v["started"]) <= first <= last <= _time(v["finished"])
                    ),
                    None,
                )
                if invocation:
                    pairs.append(
                        dict(
                            engine="gpu",
                            seconds=elapsed,
                            accepted=invocation["code"] == 0
                            and final["verdict"]["verdict"] == "PASS",
                            start=_time(invocation["started"]),
                            end=_time(invocation["finished"]),
                        )
                    )
                    break
    return pairs


def _rates(grades, admitted, seconds):
    return dict(
        graded=grades,
        admitted=admitted,
        wall_s=round(seconds, 6) if seconds else None,
        grades_per_hour=round(grades * 3600 / seconds, 3) if seconds else None,
        admissions_per_hour=round(admitted * 3600 / seconds, 3) if seconds else None,
    )


def _combine(rounds, reference):
    valid = [r for r in rounds if r["wall_s"]]
    result = _rates(
        sum(r["graded"] for r in valid),
        sum(r["admitted"] for r in valid),
        sum(r["wall_s"] for r in valid),
    )
    result["rounds"] = [r["round"] for r in valid]
    result["speedup_vs_r2"] = (
        round(reference * len(valid) / result["wall_s"], 3)
        if valid and reference
        else None
    )
    return result


def derive_performance(data, usage):
    jobs, calibrations = _jobs()
    admitted = {}
    trials = {}
    for t in data["trials"]:
        rid = t["id"]
        row = read(BASE / "runs" / rid / "record.json")
        assert (
            row["id"] == rid
            and row["status"] == "done"
            and row["reward"] == t["reward"]
        )
        assert rid not in trials
        trials[rid] = row
    for variant in data["variants"]:
        eid = variant["id"]
        receipt = read(BASE / "receipts" / (eid + ".json"))
        assert receipt["id"] == eid and receipt["gate"]["all_controls_passed"]
        assert receipt["gate"]["bundle_sha256"] == variant["bundle_sha256"]
        admitted[eid] = (
            _time(receipt["created_at"]) if receipt.get("created_at") else None
        )
    assert len(trials) == data["audit"]["trials"] and len(admitted) == len(
        data["variants"]
    )
    assert len(usage) == sum(data["audit"]["evaluation_requests"].values())
    previous = None
    rounds = []
    reviews = {"cpu_round_2": [], "gpu": []}
    tasks = set(admitted) | {x["id"] for x in data.get("rejected_reviews", [])}
    for n in sorted({len(parse(eid)[1]) for eid in tasks}):
        windows = [r for r in jobs if r["round"] == n]
        eids = {eid for eid in tasks if len(parse(eid)[1]) == n}
        admitted_here = eids.intersection(admitted)
        gpu_admitted = 0
        for eid in sorted(eids):
            pairs = _review_pairs(eid, windows)
            for pair in pairs:
                reviews[pair["engine"]].append(pair["seconds"])
            if admitted.get(eid) and any(
                p.get("accepted") and p["start"] <= admitted[eid] <= p["end"]
                for p in pairs
            ):
                gpu_admitted += 1
        rows = [r for r in trials.values() if r["env"] in eids]
        calls = [c for c in usage if c["run"].split("--by--")[0] in eids]
        spans = [
            (_time(r["started_at"]), _time(r["completed_at"]))
            for r in rows
            if r.get("started_at") and r.get("completed_at")
        ]
        assert all(left <= right for left, right in spans)
        matching = sum(
            any(
                _time(w["started"]) <= left <= right <= _time(w["finished"])
                for w in windows
            )
            for left, right in spans
        )
        complete = n <= data["audit"]["rounds"]
        if complete:
            assert len(admitted_here) == 6 and len(rows) == 36
        end = (
            max((right for _, right in spans), default=None)
            if complete and len(spans) == 36
            else None
        )
        begin = (
            previous
            if end
            and previous
            and end > previous
            and all(
                admitted[eid] is not None and admitted[eid] >= previous
                for eid in admitted_here
            )
            and all(left >= previous for left, _ in spans)
            else None
        )
        seconds = (end - begin).total_seconds() if begin else None
        mode = (
            "early"
            if n == 1
            else "cpu"
            if n == 2 and not windows
            else "parallel"
            if matching == 36 and gpu_admitted == 6
            else "mixed"
            if windows
            else "unattributed"
        )
        rounds.append(
            dict(
                round=n,
                complete=complete,
                mode=mode,
                start_utc=_utc(begin),
                end_utc=_utc(end),
                **_rates(len(rows), len(admitted_here), seconds),
                median_evaluation_s=_median(
                    r["elapsed_s"] for r in rows if r.get("elapsed_s") is not None
                ),
                peak_graded_sessions=_peak(spans) if len(spans) == len(rows) else None,
                peak_reviewers=max((w["peak_reviewers"] for w in windows), default=0)
                or None,
                parallel_grades=matching,
                gpu_admissions=gpu_admitted,
                attempts=_attempts(rows),
                provider=_provider(calls),
                jobs=[digest(job) for job in windows],
            )
        )
        previous = end
    cpu = next((x for x in rounds if x["round"] == 2 and x["mode"] == "cpu"), None)
    base = cpu["wall_s"] if cpu else None
    return dict(
        rounds=rounds,
        cpu_round_2=cpu,
        parallel_complete=_combine(
            [r for r in rounds if r["mode"] == "parallel"], base
        ),
        post_round_2=_combine([r for r in rounds if r["round"] > 2], base),
        reviews={
            k: dict(pairs=len(v), median_s=_median(v)) for k, v in reviews.items()
        },
        calibration=calibrations,
        provider=_provider(usage),
        attempts=_attempts(trials.values()),
    )


def describe_performance(info):
    def number(x):
        return "—" if x is None else f"{x:.2f}"

    out = [
        "## Throughput and reliability",
        "",
        "Each interval starts at the preceding round’s last grade and ends at this round’s last grade. This includes time spent revising tasks, waiting for resources and restarting jobs. The first round has no preceding grade. Rates require a complete round with a verified interval.",
        "",
        "| Round | Execution | Start UTC | End UTC | Grades/h | Admissions/h | Median trial (s) | Peak solvers | Peak reviewers |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {
        "early": "Initial",
        "cpu": "CPU reviewer",
        "parallel": "Parallel",
        "mixed": "Mixed",
        "unattributed": "Unattributed",
    }

    def stamp(value):
        return _time(value).strftime("%m-%d %H:%M:%S") if value else "—"

    for r in info["rounds"]:
        label = labels[r["mode"]] if r["complete"] else f"Partial ({r['graded']}/36)"
        out.append(
            f"| {r['round']} | {label} | {stamp(r['start_utc'])} | {stamp(r['end_utc'])} | "
            f"{number(r['grades_per_hour'])} | {number(r['admissions_per_hour'])} | "
            f"{number(r['median_evaluation_s'])} | {r['peak_graded_sessions'] or '—'} | "
            f"{r['peak_reviewers'] or '—'} |"
        )
    out += [
        "",
        "A solver session runs from the start of the graded attempt through its recorded completion. Reviewer peaks are sampled from the inference server. A blank measurement has no verified timing evidence. Parallel rounds require six admissions with GPU review receipts and all 36 graded attempts within those jobs. A mixed round has only partial coverage by these records.",
    ]
    p = info["parallel_complete"]
    all_after = info["post_round_2"]
    for row, name in (
        (all_after, "All completed intervals after round two"),
        (p, "Fully parallel intervals"),
    ):
        if row["speedup_vs_r2"] is not None:
            out += [
                "",
                f"{name} (rounds {', '.join(map(str, row['rounds']))}) averaged **{number(row['grades_per_hour'])} grades per hour** and {number(row['admissions_per_hour'])} admissions per hour, {number(row['speedup_vs_r2'])}× the round two rate. This uses total grades divided by total wall time.",
            ]
        if row["rounds"] == p["rounds"]:
            break
    a, b = info["reviews"]["cpu_round_2"], info["reviews"]["gpu"]
    if a["pairs"] and b["pairs"]:
        out += [
            "",
            f"Median two-pass task review took {number(a['median_s'])} s on CPU ({a['pairs']} pairs in round two) and {number(b['median_s'])} s on GPU ({b['pairs']} pairs). These timings include rejected reviews, count cached pairs once and exclude control execution. The tasks and their lengths differ.",
        ]
    calibrations = info["calibration"]
    if calibrations:
        cpu = calibrations[0]
        gpu = _median(c["gpu_median_s"] for c in calibrations)
        wall = _median(c["gpu_wall_s"] for c in calibrations)
        out += [
            "",
            f"On the same six calibration inputs, the median two-pass CPU time was {number(cpu['cpu_median_s'])} s. Across {len(calibrations)} verified GPU batches, the median of the per-batch medians was {number(gpu)} s. CPU calls totaled {number(cpu['cpu_sum_s'])} s. Median concurrent GPU batch wall time was {number(wall)} s ({number(cpu['cpu_sum_s'] / wall)}×). Calibration measures the reviewer alone.",
        ]
    u = info["provider"]
    f = info["attempts"]

    def share(count, denominator):
        return (
            f"{count}/{denominator} ({count / denominator:.2%})"
            if denominator
            else "no observations"
        )

    out += [
        "",
        f"The provider returned HTTP 429 on {share(u['http_429'], u['requests'])} evolution requests. Other recorded failures included HTTP 403 responses ({u['http_403']}), HTTP 5xx responses ({u['http_5xx']}) and transport errors ({u['transport_errors']}). Confirmed startup and provider failures accounted for {share(f['confirmed_infrastructure'], f['recorded'])} recorded attempts for graded trials. Earlier attempts without a usable failure record ({f['missing_prior_records']}) are excluded.",
    ]
    return "\n".join(out) + "\n"
