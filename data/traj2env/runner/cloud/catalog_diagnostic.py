"""Private, in-memory Catalog coverage diagnostic for both round-four histories.

Run with python -m cloud.catalog_diagnostic. Only synthetic Catalog stages are
exercised. No campaign state, submissions, grades or selection records are read.
"""

import json
import sys
from copy import deepcopy
from itertools import product
from types import ModuleType
from unittest.mock import patch

from atlas.evolution.catalog import build


def preview(old, fresh, updates, available):
    """Use the same pure preview projection as the Catalog author tests."""
    if available:
        outcome = bool(set(fresh) & {n for kind, n in updates if kind == "add"})
    else:
        outcome = {
            "unknown": "Commit failed and the table could not be refreshed to check whether it landed: catalog offline",
            "cause": "OSError",
        }
    return {"refreshes": 1, "outcome": outcome}


def examples(history):
    # Both parents use the first boolean read. An offline read followed by a
    # miss costs three units to retry. An unprobed ticket costs two to review.
    retries = [[k, [], [["add", 0]], [[[], False], [[], True]]] for k in "cuz"]
    held = ["h", [], [["add", 0]], []]
    inputs = ([held, *retries], {"h": ["absent"]}, {"c": "u"}, [6, 3])
    # c takes u's lane. z fills the first window before any second pass.
    if len(history) == 5:
        yield "lane_order", inputs, dict(
            waves=[[("c", 3), ("z", 3)], [("u", 3)]],
            pending=[], held=["h"], balance=0, expired=0,
        )
        return

    quorum = 2 if history[-1] == "b" else 1
    votes = [
        [1, "z", worker, kind]
        for worker, kind in zip("abcd", ("done", "done", "cancel", "cancel"), strict=True)
    ]
    yield "dispatch_and_finality", (*inputs, votes), dict(
        done=["z"], cancel=[], open=["c", "u"], spent=3, reserved=6,
        credit=0, expired=0, rejected=4 - quorum,
    )
    # Isolate each settlement rule as well as testing their interaction.
    yield "lane_order", (retries, {}, {"c": "u"}, [6, 3], []), dict(
        done=[], cancel=[], open=["c", "z", "u"], spent=0, reserved=9,
        credit=0, expired=0, rejected=0,
    )
    yield "blocked_ticket", ([held, retries[0]], {"h": ["absent"]}, {}, [3], []), dict(
        done=[], cancel=[], open=["c"], spent=0, reserved=3,
        credit=0, expired=0, rejected=0,
    )
    yield "late_votes", ([retries[-1]], {}, {}, [3], votes), dict(
        done=["z"], cancel=[], open=[], spent=3, reserved=0,
        credit=0, expired=0, rejected=4 - quorum,
    )


# Only the newest reference module varies. Its ancestors stay unchanged.
MUTATIONS = {
    5: {
        "waves_ignore_lanes": ("active = attempts", "active, lanes = attempts, {}"),
    },
    6: {
        "settle_ignore_lanes": (
            "waves(attempts, requires, lanes, budgets)",
            "waves(attempts, requires, {}, budgets)",
        ),
        "settle_ignore_requires": (
            "waves(attempts, requires, lanes, budgets)",
            "waves(attempts, {}, lanes, budgets)",
        ),
        "settle_accept_late_votes": (" or ticket in final):", "):"),
    },
}


def run(history, programs, checks, probes):
    # Load only the author-generated modules and checks, with fresh imports
    # for each implementation. Unexpected runtime errors abort the diagnostic.
    app = ModuleType("app")
    app.preview = preview
    with patch.dict(sys.modules, {"app": app}):
        for index, source in enumerate(programs, 1):
            name = f"app.stage{index}"
            module = ModuleType(name)
            sys.modules[name] = module
            setattr(app, f"stage{index}", module)
            exec(compile(source, name, "exec"), module.__dict__)

        namespace = {}
        exec(compile(checks, f"{history}/catalog_checks", "exec"), namespace)
        tests = {k: v for k, v in namespace.items() if k.startswith("test_")}
        assert len(tests) == checks.count("def test_") and len(tests) >= 6 * len(history)
        failed = []
        for name, check in tests.items():
            try:
                check()
            except AssertionError:
                failed.append(name)

        target = app.stage5.waves if len(history) == 5 else app.stage6.settle
        missed = []
        for name, inputs, expected in probes:
            args = deepcopy(inputs)
            for _ in range(2):
                if target(*args) != expected or args != inputs:
                    missed.append(name)
                    break
        return len(tests), failed, missed


def main():
    if not __debug__:
        raise RuntimeError("Catalog checks require Python assertions")
    groups = {}
    counts = dict(histories=0, original_checks=0, extra_examples=0)
    for parent, width in product(("aaba", "aabb"), (1, 2)):
        for suffix in product("ab", repeat=width):
            history = parent + "".join(suffix)
            nodes = [build(history[:n]) for n in range(1, len(history) + 1)]
            checks = "\n\n".join(n[k] for n in nodes for k in ("tests", "public"))
            probes = list(examples(history))
            reference = [n["reference"] for n in nodes]
            alternative = [n["alternative"] for n in nodes]
            for version, programs in (("reference", reference), ("alternative", alternative)):
                total, failed, missed = run(history, programs, checks, probes)
                if failed or missed:
                    raise ValueError((history, version, failed, missed))
            counts["histories"] += 1
            counts["original_checks"] += total
            counts["extra_examples"] += len(probes)

            for rule, (old, new) in MUTATIONS[len(history)].items():
                assert reference[-1].count(old) == 1, (history, rule)
                mutant = [*reference[:-1], reference[-1].replace(old, new)]
                _, failed, missed = run(history, mutant, checks, probes)
                group = groups.setdefault(
                    rule, dict(original_detected=[], diagnostic_only={}, undetected=[])
                )
                if failed:
                    group["original_detected"].append(history)
                elif missed:
                    group["diagnostic_only"][history] = missed
                else:
                    group["undetected"].append(history)
    assert counts["histories"] == 12
    totals = {
        key: sum(len(group[key]) for group in groups.values())
        for key in ("original_detected", "diagnostic_only", "undetected")
    }
    assert sum(totals.values()) == 28
    summary = dict(passed_per_implementation=counts, mutant_counts=totals, mutants=groups)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
