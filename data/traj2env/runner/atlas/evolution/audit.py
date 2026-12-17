"""Recompute eligibility, selections, submissions, control results and costs."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from math import isclose

from harbor.models.task.task import Task
from tasksmith.gate import compute_spec_test_sha256, compute_workspace_manifest_sha256

from ..convert import scan_trajectory
from ..exports import tool_stats
from ..meter import totals, transaction
from ..recover import exact_files
from ..spec import BUDGET_USD, CELLS, HARNESSES, digest, now, read, save
from .author import PROTECTED, PUBLIC, additions
from .journal import hold
from .plan import (
    BASE,
    BUNDLES,
    RECORDS,
    ROUNDS,
    SELECTION,
    TRIALS,
    TS_REV,
    baseline,
    parent,
    parse,
    results,
    run_ids,
    tasks,
    trial,
)
from .runtime import check_receipt, names, starter


@cache
def checked_task(eid):
    family, path = parse(eid)
    bundle = BUNDLES / eid
    record = read(RECORDS / (eid + ".json"))
    check_receipt(bundle, record)
    assert (record["parent"], record["family"], record["round"]) == (
        parent(eid),
        family,
        len(path),
    )
    assert record["tasksmith_revision"] == TS_REV
    assert record["tests"] == len(names(bundle))
    assert record["gate"]["spec_test_sha256"] == compute_spec_test_sha256(bundle)
    assert record["gate"][
        "workspace_manifest_sha256"
    ] == compute_workspace_manifest_sha256(bundle / "environment")
    upstream = (BUNDLES if len(path) > 1 else BASE / "parents") / parent(eid)
    ctx = starter(bundle)
    assert Task(bundle).instruction.strip() == ctx.prompt.strip()
    assert (
        (bundle / PROTECTED)
        .read_text()
        .startswith((upstream / PROTECTED).read_text().rstrip())
    )
    assert len(names(bundle)) >= len(names(upstream)) + 5
    assert record["stage_hashes"] == [digest(k) for k in additions(family, path)]
    for p, v in starter(upstream).files.items():
        if p == PUBLIC:
            assert ctx.files[p].startswith(v.rstrip())
        else:
            assert ctx.files[p] == v
    assert not any(p.startswith(("tests/", "solution/", "probes/")) for p in ctx.files)
    assert (bundle / "solution/solve.sh").read_bytes() != (
        bundle / "probes/valid_alternative.sh"
    ).read_bytes()
    neg = record["details"]["known_wrong_probe"]
    assert neg["failures"] and all(
        k.startswith("test_s" + str(len(path)) + "_") for k in neg["failures"]
    )
    return ctx


def _scan(row):
    rid = row["id"]
    path = TRIALS / rid / "trajectory.json"
    assert digest(read(path)) == row["trace_sha256"]
    result = scan_trajectory(path)
    if result != (True, "clean"):
        raise ValueError((rid, result))
    assert digest(read(path)) == row["trace_sha256"]
    return rid


def _scan_all(rows):
    # Only the read-only scanner subprocesses overlap. Keep all ledger checks
    # and selection validation on the coordinator and require every result.
    with ThreadPoolExecutor(max_workers=6) as pool:
        checked = list(pool.map(_scan, rows))
    assert checked == [row["id"] for row in rows]
    assert len(set(checked)) == len(rows)
    return len(checked)


def check_run(row, scan=False):
    rid = row["id"]
    d = TRIALS / rid
    assert row["status"] == "done" and row["stage"] == "evaluation"
    eid = row["env"]
    assert rid in run_ids(eid)
    desc = checked_task(eid)
    trace = read(d / "trajectory.json")
    assert digest(trace) == row["trace_sha256"]
    agent = trace["agent"]
    h, m = CELLS[row["cell"]]
    assert (agent["name"], agent["model_name"], agent["version"]) == (
        h,
        m,
        HARNESSES[h],
    )
    assert desc.instruction() == trace["steps"][0]["message"]
    project = exact_files(trace, desc)
    v = read(d / "verifier.json")
    assert v["environment"] == eid and v["project_sha256"] == row[
        "final_sha256"
    ] == digest(project)
    assert v["starter_sha256"] == row["start_sha256"] == desc.fingerprint
    assert v["reward"] == row["reward"] and row["reward"] in (0, 1)
    keys = names(BUNDLES / eid)
    assert v["total_tests"] == len(keys) and v["test_names"] == keys
    if v["evaluation_status"] == "graded":
        assert v["failed_tests"] == len(v["failures"]) == len(set(v["failures"]))
        assert set(v["failures"]) <= set(keys)
        assert (
            v["executed_tests"]
            == v["total_tests"]
            == v["passed_tests"] + v["failed_tests"]
        )
        assert int(not v["failures"]) == v["reward"]
    else:
        assert (
            v["evaluation_status"] == "invalid_submission"
            and v["reward"] == v["executed_tests"] == 0
        )
    assert trace["steps"][-1]["extra"]["origin"] == "submission_check"
    checks = read(d / "checks.json")
    assert checks[0]["status"] != 0 and checks[0]["sha256"] == digest(desc.files)
    assert (
        checks[-1]["sha256"] == v["project_sha256"]
        and checks[-1]["status"] == trace["steps"][-1]["extra"]["exit_code"]
    )
    attempts = sum("action" in e.get("extra", {}) for e in trace["steps"])
    assert attempts <= 60 and attempts <= row["tool_calls"]
    assert 0 < read(d / "harness.json")["proxy_requests"] <= 48
    assert all(desc.files[x] == project[x] for x in desc.protected)
    if scan:
        _scan(row)
    usage = totals(rid)
    assert isclose(usage["spent_usd"], row["cost_usd"], abs_tol=1e-10)
    assert usage["requests"] == row["requests"]
    return trace["session_id"], tool_stats(trace)


def audit(complete=False, scan=False):
    root = read(SELECTION / "round-0.json")
    assert baseline() == root
    iterations = 0
    seen = set()
    eligible = []
    verified = []
    ids = set()
    for level in range(1, ROUNDS + 1):
        prev = SELECTION / f"round-{level - 1}.json"
        if not prev.exists():
            break
        for eid in tasks(level):
            if not (RECORDS / (eid + ".json")).exists():
                continue
            ctx = checked_task(eid)
            assert ctx.fingerprint not in seen
            seen.add(ctx.fingerprint)
            eligible.append(eid)
            for rid in run_ids(eid):
                val = trial(rid)
                if val["status"] != "done":
                    continue
                sid, _ = check_run(val)
                assert sid not in ids
                ids.add(sid)
                verified.append(val)
        result_path = SELECTION / f"round-{level}.json"
        if result_path.exists():
            assert read(result_path) == results(level)
            iterations = level
    assert set(eligible) == {p.stem for p in RECORDS.glob("*.json")}
    nscan = _scan_all(verified) if scan else 0
    total = totals()
    interrupted = hold()
    assert total["spent_usd"] + total["reserved_usd"] + interrupted + 50 <= BUDGET_USD
    done = {v["id"] for v in verified}
    with transaction() as c:
        usage = [
            dict(r)
            for r in c.execute(
                "SELECT run,usd,reserved,status FROM calls WHERE run LIKE '%--ts-%'"
            )
        ]
    if complete:
        assert (
            iterations == ROUNDS
            and len(eligible) == 36
            and len(verified) == len(ids) == 216
        )
        assert (
            done
            == {r["run"] for r in usage}
            == {p.parent.name for p in TRIALS.glob("*/record.json")}
        )
        assert all(r["status"] != "inflight" for r in usage)
        assert isclose(
            sum(r["cost_usd"] for r in verified),
            sum(x["usd"] for x in usage),
            abs_tol=1e-8,
        )
    out = {
        "at": now(),
        "complete": complete,
        "rounds": iterations,
        "tasksmith_revision": TS_REV,
        "baseline_commit": root["baseline_commit"],
        "distinct_tasks": len(seen),
        "eligible_ids": eligible,
        "graded_ids": sorted(done),
        "controls": 5 * len(eligible),
        "blind_reviews_accepted": len(eligible),
        "unique_sessions": len(ids),
        "atif_scans": nscan,
        "passed": int(sum(v["reward"] for v in verified)),
        "trials": len(verified),
        "terminations": dict(Counter(v["termination"] for v in verified)),
        "attempts": sum(v["attempt"] for v in verified),
        "evaluation_requests": dict(Counter(u["status"] for u in usage)),
        "evaluation_cost_usd": round(sum(v["cost_usd"] for v in verified), 10),
        "combined_ledger": total,
        "interrupted_batch_allowance_usd": interrupted,
        "cost_ceiling_usd": BUDGET_USD,
        "jobs_budget_usd": 50,
    }
    save(BASE / ("audit.json" if complete else "preflight.json"), out)
    print(
        "Verified",
        len(verified),
        "sessions,",
        out["passed"],
        "passes,",
        len(seen),
        "distinct tasks,",
        out["controls"],
        "controls and",
        nscan,
        "ATIF scans.",
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    p.add_argument("--scan", action="store_true")
    opts = p.parse_args()
    audit(opts.complete, opts.scan)
