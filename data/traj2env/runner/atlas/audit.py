"""Verify source identity, environment controls, trace reconstruction and grades."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from functools import cache

from harbor.models.task.task import Task

from .convert import scan_trajectory, source_for_env, starter_for
from .episode import checked_name
from .meter import totals, transaction
from .recover import ending, exact_files
from .spec import (
    BUDGET_USD,
    CELLS,
    ENVS,
    HARNESSES,
    INPUTS,
    REV,
    ROOT,
    RUNS,
    SEEDS,
    digest,
    now,
    plan,
    read,
    save,
    source_path,
)


@cache
def starter(eid):
    return starter_for(eid)


def verify_controls(record):
    controls = record["controls"]
    if [x["name"] for x in controls] != [
        "original_fix",
        "original_fix_again",
        "do_nothing",
        "tamper_with_check",
    ]:
        raise ValueError("Missing or reordered controls")
    for item, expected in zip(controls, [1, 1, 0, 0], strict=True):
        if (
            item["exit_code"] != 0
            or item["expected"] != expected
            or float(item["reward"]) != expected
        ):
            raise ValueError("Incorrect environment control")
    if record["gate"] != "clean":
        raise ValueError("Trace did not pass the conversion gate")


def verify_environment(eid, record):
    d = ENVS / eid
    verify_controls(record)
    source = source_for_env(eid)
    assert digest(source.read_bytes()) == record["source_sha256"]
    desc = starter(eid)
    assert record["fingerprint"] == desc.fingerprint
    assert Task(d / "task").instruction
    for path, content in desc.files.items():
        assert (
            d / "task/environment/before" / checked_name(path)
        ).read_bytes() == content.encode(), (eid, path)
    if source.name == "continuation.json":
        continuation = read(source)
        t = read(RUNS / eid / "trajectory.json")
        agent = read(RUNS / eid / "record.json")
        assert agent["reward"] == 0 and agent["trace_sha256"] == digest(t)
        n = len(t["steps"])
        assert continuation["steps"][:n] == t["steps"]
        assert continuation["extra"]["agent_prefix_sha256"] == digest(t)
        assert continuation["extra"]["reference_sha256"] == digest(
            source_path(agent["seed"]).read_bytes()
        )
        assert all(
            event["extra"]["origin"] == "reference_completion"
            and event["llm_call_count"] == 0
            for event in continuation["steps"][n:]
        )
        assert digest(desc.files) == agent["final_sha256"]
        assert record["first_step"] == n
        assert read(d / "direct-rejection.json")["reason"] == "no_repair"
    assert len(set(record["fail_to_pass"])) == record["new_tests_passed"] > 0
    assert len(set(record["pass_to_pass"])) == record["preserved_tests"]
    assert not set(record["fail_to_pass"]).intersection(record["pass_to_pass"])


def verify_run(trial, stage, rec, scan):
    rid = trial["id"]
    d = RUNS / rid
    eid = trial.get("env", trial["seed"] + "--original")
    assert rec["id"] == rid and rec["stage"] == stage and rec["env"] == eid
    assert rec["cell"] == trial["cell"] and rec["seed"] == trial["seed"]
    v = read(d / "verifier.json")
    meta = read(ENVS / eid / "record.json")
    assert meta["status"] == "done"
    assert (
        v["evaluation_status"] == "graded"
        and v["reward"] == rec["reward"]
        and rec["reward"] in (0, 1)
    )
    assert v["environment"] == eid
    assert v["starter_sha256"] == rec["start_sha256"] == meta["fingerprint"]
    assert (
        v["f2p_total"] == meta["new_tests_passed"]
        and v["p2p_total"] == meta["preserved_tests"]
    )
    if v["reward"] == 1:
        assert v["f2p_passed"] == v["f2p_total"] and v["p2p_passed"] == v["p2p_total"]
        assert v.get("tamper_check") == "passed" and not v["regressions"]
    trace = read(d / "trajectory.json")
    assert rec["trace_sha256"] == digest(trace)
    h, m = CELLS[rec["cell"]]
    assert (
        trace["agent"]["name"] == h
        and trace["agent"]["version"] == HARNESSES[h]
        and trace["agent"]["model_name"] == m
    )
    desc = starter(eid)
    assert desc.instruction() == trace["steps"][0]["message"]
    files = exact_files(trace, desc)
    assert v["project_sha256"] == rec["final_sha256"] == digest(files)
    assert trace["steps"][-1]["extra"]["origin"] == "submission_check"
    checks = read(d / "checks.json")
    assert checks[0]["status"] != 0 and checks[0]["sha256"] == digest(desc.files)
    assert checks[-1]["sha256"] == v["project_sha256"]
    assert checks[-1]["status"] == trace["steps"][-1]["extra"]["exit_code"]
    used = sum("action" in e.get("extra", {}) for e in trace["steps"])
    assert used <= 60 and rec["tool_calls"] >= used
    if scan:
        assert scan_trajectory(d / "trajectory.json") == (True, "clean")
    cost = totals(rid)
    assert math.isclose(cost["spent_usd"], rec["cost_usd"], abs_tol=1e-10)
    assert cost["requests"] == rec["requests"]
    attempts = rec.get("attempt", 1)
    calls = read(d / "harness.json")["proxy_requests"]
    assert 0 < calls <= 48
    for i in range(1, attempts):
        directory = d / f"attempt-{i}"
        prior = read(directory / "record.json")
        assert prior["status"] != "done" and not (directory / "verifier.json").exists()
        calls += read(directory / "harness.json")["proxy_requests"]
        if (directory / "incomplete.json").is_file():
            unfinished = read(directory / "incomplete.json")
            assert unfinished["session_id"] != trace["session_id"]
            exact_files(unfinished, desc)
    assert calls == cost["requests"]
    return trace["session_id"], ending(trace, None)


def audit(*, complete=False, scan=False):
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    manifest = read(INPUTS / "manifest.json")
    assert manifest["revision"] == REV and len(manifest["files"]) == len(SEEDS)
    for seed in SEEDS:
        p = source_path(seed)
        assert manifest["files"][p.name] == digest(p.read_bytes())
    design = plan()
    outcomes = {}
    sessions = set()
    ends = Counter()
    starters = set()
    origins = Counter()
    for stage in ("environments", "generation", "evaluation"):
        done = passed = 0
        for item in design[stage]:
            eid = item["id"]
            p = (ENVS if stage == "environments" else RUNS) / eid / "record.json"
            if not p.is_file():
                continue
            rec = read(p)
            if rec["status"] != "done":
                continue
            try:
                if stage == "environments":
                    verify_environment(eid, rec)
                    origins[
                        rec.get(
                            "provenance", "agent_repair" if item["cell"] else "original"
                        )
                    ] += 1
                    starters.add(rec["fingerprint"])
                else:
                    sid, end = verify_run(item, stage, rec, scan)
                    assert sid not in sessions and end
                    sessions.add(sid)
                    ends[end] += 1
                    passed += int(rec["reward"])
            except (ValueError, KeyError, TypeError, AssertionError, OSError) as error:
                raise RuntimeError("Audit failed for " + eid) from error
            done += 1
        result = {"verified": done, "planned": len(design[stage])}
        if stage != "environments":
            result["passed"] = passed
        outcomes[stage] = result
        print(stage, result, flush=True)
        if complete and done != len(design[stage]):
            raise ValueError("Incomplete stage " + stage)
    account = totals()
    assert account["spent_usd"] + account["reserved_usd"] <= BUDGET_USD
    with transaction() as db:
        states = {
            r[0]: r[1]
            for r in db.execute("SELECT status,count(*) FROM calls GROUP BY status")
        }
    if complete:
        assert "inflight" not in states
        assert len(sessions) == 336
        assert {p.parent.name for p in RUNS.glob("*/record.json")} == {
            x["id"] for group in ("generation", "evaluation") for x in design[group]
        }
        assert {p.parent.name for p in ENVS.glob("*/record.json")} == {
            x["id"] for x in design["environments"]
        }
    result = {
        "at": now(),
        "revision": REV,
        "complete": complete,
        "atif_scan_all": scan,
        "stages": outcomes,
        "controls_checked": 4 * outcomes["environments"]["verified"],
        "origins": dict(origins),
        "distinct_starters": len(starters),
        "unique_sessions": len(sessions),
        "interrupted_attempts": sum(
            1
            for p in RUNS.glob("*/attempt-*/record.json")
            if read(p)["status"] != "done"
        ),
        "terminations": dict(ends),
        "calls": states,
        "accounting": account,
    }
    print(
        "Distinct starters",
        len(starters),
        "Origins",
        dict(origins),
        "Terminations",
        dict(ends),
        flush=True,
    )
    save(ROOT / ("audit.json" if complete else "audit-partial.json"), result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--complete", action="store_true")
    p.add_argument("--scan", action="store_true")
    a = p.parse_args()
    audit(complete=a.complete, scan=a.scan)
