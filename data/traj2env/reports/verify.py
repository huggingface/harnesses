"""Check the frozen Atlas tables and the two separate follow-up studies offline."""

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATLAS = HERE / "atlas"
DIAG = HERE / "unchanged"
CELLS = [f"{h}-{m}" for m in ("inkling", "qwen", "glm") for h in ("pi", "opencode")]
FAMILIES = ("queue", "catalog", "telemetry")


def read(path):
    return json.loads(path.read_bytes())


def rows(name):
    with (DIAG / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_snapshot():
    path = ATLAS / "snapshot.json"
    frozen = read(DIAG / "frozen-source.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen["snapshot_sha256"]
    data = read(path)
    assert data["export_commit"] == frozen["original_runner"]
    starters = data["baseline"]["ranked"]
    assert len({s["fingerprint"] for s in starters}) == len(starters) == 9
    assert sum(len(s["environments"]) for s in starters) == 49
    assert (sum(s["passed"] for s in starters), sum(s["trials"] for s in starters)) == (
        263,
        294,
    )
    variants = {v["id"]: v for v in data["variants"]}
    trials = {t["id"]: t for t in data["trials"]}
    assert len(variants) == len(data["variants"]) == 36
    assert len({v["fingerprint"] for v in variants.values()}) == 36
    assert len(trials) == len(data["trials"]) == 216
    assert set(trials) == {f"{v}--by--{c}" for v, c in product(variants, CELLS)}
    assert data["image_replays"] == {"images": 36, "trials": 216, "controls": 180}
    assert (
        sum(t["reward"] for t in trials.values()) == frozen["benchmark_passes"] == 149
    )
    for v in variants.values():
        group = [trials[f"{v['id']}--by--{c}"] for c in CELLS]
        assert v["controls_passed"] == 5 and v["trials"] == 6
        for c, t in zip(CELLS, group):
            assert (t["variant"], t["cell"], t["round"]) == (v["id"], c, v["round"])
            assert t["reward"] == v[c] == int(t["tests_passed"] == t["tests_total"])
        for dst, src in (
            ("passed", "reward"),
            ("tests_passed", "tests_passed"),
            ("tests_total", "tests_total"),
        ):
            assert v[dst] == sum(t[src] for t in group)
    for family in FAMILIES:
        parent = family + "--original"
        for n in range(1, 7):
            pair = [
                v
                for v in variants.values()
                if v["round"] == n and v["family"] == family
            ]
            assert len(pair) == 2 and {v["parent"] for v in pair} == {parent}
            winner = min(
                pair,
                key=lambda v: (
                    v["passed"],
                    Fraction(v["tests_passed"], v["tests_total"]),
                    v["id"],
                ),
            )
            parent = winner["id"]
            assert [v["id"] for v in pair if v["selected"]] == [parent]
            assert data["rounds"][str(n)]["selected"][family] == parent
    print("Atlas: 263/294 baseline, 149/216 evolved, 18 selections and 180 controls.")
    return trials, variants


def verify_followup(trials):
    original = {t["id"]: t for t in trials.values() if not t["source_writes"]}
    records = rows("original-47.csv")
    assert len(original) == len(records) == 47 and not any(
        t["reward"] for t in original.values()
    )
    assert {r["id"]: r["trace_sha256"] for r in records} == {
        k: t["trace_sha256"] for k, t in original.items()
    }
    tasks = {t["variant"] for t in original.values()}
    assert len(tasks) == 19 and {r["task"] for r in rows("tasks.csv")} == tasks
    attempts = rows("trials.csv")
    scores = {"control": 19, "repair": 18, "flat": 22}
    assert len(attempts) == 141
    assert {(r["id"], r["arm"]) for r in attempts} == set(product(original, scores))
    assert Counter(r["arm"] for r in attempts if r["score"] == "1") == scores
    for r in attempts:
        assert r["historical_sha256"] == original[r["id"]]["trace_sha256"]
        assert r["replayed"] == "1" and r["score"] in ("0", "1")
        if r["score"] == "1":
            assert r["supplemental_pass"] == "1"
    passed = {k for k, t in trials.items() if t["variant"] in tasks and t["reward"]}
    audit = rows("historical-passes.csv")
    assert len(audit) == len(passed) == 54 and {r["id"] for r in audit} == passed
    for r in audit:
        assert r["replay_match"] == r["supplemental_pass"] == "1"
        assert r["trace_sha256"] == trials[r["id"]]["trace_sha256"]
    faults = rows("faults.csv")
    assert len(faults) == 42 and sum(int(r["escaped_original"]) for r in faults) == 33
    assert all(int(r["additional_rejects"]) > 0 for r in faults)
    print(
        "Diagnostic: 47 unchanged originals, 141 fresh trials, 54 historical passes and 42 faults."
    )
    return {
        r["id"]: {
            "read_only_at_cap": "limit",
            "read_only_below_cap": "short",
            "every_edit_rejected": "rejected",
        }[r["outcome"]]
        for r in records
    }


def verify_overview(trials, variants, unchanged):
    html = (ATLAS / "overview.html").read_text(encoding="utf-8")
    panels, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
    seen = set()
    for panel in panels:
        key = panel["f"].lower() + "--ts-" + panel["a"].lower()
        v = variants[key]
        assert (panel["r"], panel["w"], panel["c"]) == (
            v["round"],
            v["selected"],
            v["checks"],
        )
        group = [trials[f"{key}--by--{c}"] for c in CELLS]
        assert panel["p"] == [t["tests_passed"] for t in group]
        assert panel["y"] == [
            unchanged.get(t["id"], t["first_miss_class"]) for t in group
        ]
        seen.add(key)
    assert len(panels) == len(seen) == len(variants)
    print("Overview: every task and all 216 outcomes match the frozen records.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    trials, variants = verify_snapshot()
    verify_overview(trials, variants, verify_followup(trials))
    sys.stdout.flush()
    subprocess.run(
        [sys.executable, "-I", "-B", HERE / "token-budget/check_results.py"], check=True
    )
