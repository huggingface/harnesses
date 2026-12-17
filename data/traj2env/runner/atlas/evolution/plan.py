"""Rank distinct starters, then branch and select after all six grades are in."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from fractions import Fraction

from ..spec import CELLS, ROOT, digest, read, save

TS_REV = "0bf446e1c933299df02cb90839133c394335f34c"
FAMILIES = ("queue", "catalog", "telemetry")
CHOICES = {"a": "extend_dag_length", "b": "tighten_graded_constraint"}
ROUNDS = 6
BASE = ROOT / "evolution"
BUNDLES = BASE / "tasks"
RECORDS = BASE / "receipts"
TRIALS = BASE / "runs"
BASELINE = ROOT / "publication" / "atlas"
SELECTION = BASE / "selection"
VM_TAG = "atlas-offline-py:3.12"
VM_CONFIG = "sha256:349bcd1e1f7cd5353cc78517d1e0bdd9617fce2001ddf89dcf9dd6ed1c0759a4"
IMAGE = "atlas-offline-py@sha256:4e5cf42277a27d2d88bf76aa6d8e86284e3a23ddb6f5b943cfc7a451be082c41"


def rank_starters(rows):
    by_fp = defaultdict(list)
    seen = set()
    for row in rows:
        if (
            row["status"] != "done"
            or row["cell"] not in CELLS
            or float(row["reward"]) not in (0, 1)
        ):
            raise ValueError("Ungraded input")
        key = row["env"], row["cell"]
        if key in seen:
            raise ValueError("Duplicate input")
        seen.add(key)
        by_fp[row["fingerprint"]].append(row)
    result = []
    for fp, group in by_fp.items():
        envs = sorted({r["env"] for r in group})
        seeds = {r["seed"] for r in group}
        if len(seeds) != 1 or len(group) != len(envs) * len(CELLS):
            raise ValueError("Unbalanced design")
        n = sum(int(float(r["reward"])) for r in group)
        seed = next(iter(seeds))
        result.append(
            {
                "seed": seed,
                "fingerprint": fp,
                "environments": envs,
                "passed": n,
                "trials": len(group),
                "cell_passes": {
                    k: sum(int(float(r["reward"])) for r in group if r["cell"] == k)
                    for k in CELLS
                },
            }
        )
    return sorted(
        result, key=lambda r: (Fraction(r["passed"], r["trials"]), r["fingerprint"])
    )


def baseline():
    path = BASE / "source" / "evaluation.csv"
    if not path.exists():
        save(path, (BASELINE / "evaluation.csv").read_bytes())
    state = read(ROOT / "published.json")
    assert state["hashes"]["atlas/evaluation.csv"] == digest(path.read_bytes())
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    ranked = rank_starters(rows)
    assert (
        len(rows) == 294
        and len(ranked) == 9
        and sum(x["passed"] for x in ranked) == 263
    )
    hardest = ranked[:3]
    assert tuple(x["seed"] for x in hardest) == FAMILIES
    for row in hardest:
        name = row["seed"] + "--original"
        assert name in row["environments"]
        assert (
            read(ROOT / "envs" / name / "record.json")["fingerprint"]
            == row["fingerprint"]
        )
    return {
        "baseline_commit": state["commit"],
        "source_sha256": digest(path.read_bytes()),
        "ranked": ranked,
        "selected": [f + "--original" for f in FAMILIES],
        "tasksmith_revision": TS_REV,
    }


def parse(eid):
    match = re.fullmatch(r"(queue|catalog|telemetry)--ts-([ab]{1,6})", eid)
    if not match:
        raise ValueError("Invalid child id")
    return match.groups()


def child(seed, history):
    eid = seed + "--ts-" + history
    parse(eid)
    return eid


def parent(eid):
    seed, h = parse(eid)
    return seed + "--original" if len(h) == 1 else child(seed, h[:-1])


def run_ids(eid):
    parse(eid)
    return [eid + "--by--" + cell for cell in CELLS]


def tasks(n):
    if not 1 <= n <= ROUNDS:
        raise ValueError(n)
    history = {s: "" for s in FAMILIES}
    if n > 1:
        prev = read(SELECTION / f"round-{n - 1}.json")
        for s in FAMILIES:
            family, h = parse(prev["selected"][s])
            assert family == s and len(h) == n - 1
            history[s] = h
    return [child(s, history[s] + k) for s in FAMILIES for k in CHOICES]


def trial(rid):
    eid, cell = rid.split("--by--")
    parse(eid)
    if cell not in CELLS:
        raise ValueError(cell)
    path = TRIALS / rid / "record.json"
    if not path.exists():
        return {"id": rid, "cell": cell, "env": eid, "status": "pending"}
    r = read(path)
    assert (r["id"], r["cell"], r["env"]) == (rid, cell, eid)
    return r


def score(eid):
    values = [trial(rid) for rid in run_ids(eid)]
    if any(x["status"] != "done" for x in values):
        raise ValueError("Missing fresh grades for " + eid)
    checks = 0
    total = 0
    costs = 0
    for r in values:
        verdict = read(TRIALS / r["id"] / "verifier.json")
        assert verdict["reward"] == r["reward"] and r["reward"] in (0.0, 1.0)
        assert verdict["project_sha256"] == r["final_sha256"]
        checks += verdict["passed_tests"]
        total += verdict["total_tests"]
        costs += r["cost_usd"]
    return {
        "id": eid,
        "parent": parent(eid),
        "passed": int(sum(v["reward"] for v in values)),
        "trials": len(values),
        "cell_rewards": {v["cell"]: int(v["reward"]) for v in values},
        "checks_passed": checks,
        "checks_total": total,
        "usd": round(costs, 10),
    }


def score_key(row):
    # First compare exact passes. Ties use behavior on the full checks, then a stable ID.
    return (
        row["passed"],
        Fraction(row["checks_passed"], row["checks_total"]),
        row["id"],
    )


def results(n):
    scores = [score(eid) for eid in tasks(n)]
    selected = {}
    for seed in FAMILIES:
        pair = [s for s in scores if parse(s["id"])[0] == seed]
        assert len(pair) == 2 and pair[0]["parent"] == pair[1]["parent"]
        selected[seed] = min(pair, key=score_key)["id"]
    return {
        "round": n,
        "scores": scores,
        "selected": selected,
        "selection_rule": "Within each family retain the lower pass count, then the lower fraction of all checks passed, then the first task ID.",
    }


def freeze(n):
    record = baseline() if n == 0 else results(n)
    path = SELECTION / f"round-{n}.json"
    if path.exists():
        if read(path) != record:
            raise ValueError("Attempted to change a frozen decision")
    else:
        save(path, record)
    return record


if __name__ == "__main__":
    import sys

    print(freeze(int(sys.argv[1]))["selected"])
