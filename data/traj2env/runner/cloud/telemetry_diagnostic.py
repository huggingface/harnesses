"""Private, in-memory coverage diagnostic for the generated telemetry stages.

Run with python -m cloud.telemetry_diagnostic in the runner test environment.
This uses the fixture preview API. No baseline repair, grading or selection runs.
"""

import json
import sys
from collections import Counter
from itertools import product
from types import ModuleType
from unittest.mock import patch

from atlas.evolution.telemetry import build
from tests.test_evo_telemetry import _preview

PARENTS = ("aaaa", "aaab")
CONTINUATIONS = ("a", "b", "aa", "ab", "ba", "bb")


def _mutations(history):
    # Mutate only local source strings, before importing any dependent stage.
    yield "invalid_suffix", 5, "if (type(packet)", "if (invalid or type(packet)"
    yield (
        "zero_remaining",
        5,
        "result.update(invalid=",
        'result.update(remaining=dict.fromkeys(result["remaining"], 0), invalid=',
    )
    if len(history) == 6 and history[5] == "b":
        yield (
            "body_only",
            6,
            "if pending[key] != (attrs, body):",
            "if pending[key][1] != body:",
        )
    if len(history) == 6 and history[4] == "b":
        yield (
            "reopen_conflict",
            6,
            '("delivered", "dropped", "conflict", "oversize")',
            '("delivered", "dropped", "oversize")',
        )


def _extra(app, history):
    """Literal examples, independent of the generated tests and solutions."""
    settle = app.stage5.settle
    batch = [("x", {}, "x", None)]
    aliases = {"default": "D"}
    mixed = settle(batch, aliases, {"D": 2}, 2, [(1, 1, "drop"), (0, 1, "ok")])
    unspent = settle(batch, aliases, {"D": 3}, 2, [(0, 1, "ok")])
    passed = {
        "invalid_suffix": mixed["invalid"] == [0] and mixed["delivered"] == ["x"],
        "zero_remaining": unspent["remaining"] == {"D": 1},
    }
    if len(history) == 5:
        return passed

    rollover = app.stage6.rollover
    changed = rollover(
        batch,
        {"default": "D", "other": "T"},
        {"D": 2},
        2,
        [],
        [("x", {"route": "other"}, "x", None)],
        {"D": 2, "T": 2},
    )
    frozen = history[5] == "b"
    passed["body_only"] = (
        changed["suppressed"] == (["x"] if frozen else [])
        and changed["admission"]["admitted"] == [("x", "D" if frozen else "T", 0, "x")]
    )

    disputed = rollover(
        batch,
        aliases,
        {"D": 2},
        2,
        [(0, 2, "ok"), (0, 2, "retry")],
        [("x", {}, "x", None)],
        {"D": 2},
    )
    terminal = history[4] == "b"
    expected = [] if terminal else [("x", "D", 0, "x")]
    passed["reopen_conflict"] = (
        disputed["suppressed"] == (["x"] if terminal else [])
        and disputed["admission"]["admitted"] == expected
    )
    return passed


def _subclass(app):
    # Observe the two implementations without assigning a label to a str subclass.
    class Status(str):
        pass

    result = app.stage5.settle(
        [("x", {}, "x", None)], {"default": "D"}, {"D": 2}, 2, [(0, 1, Status("ok"))]
    )
    if result["delivered"] == ["x"] and result["invalid"] == []:
        return "accepted"
    if result["retry"] == ["x"] and result["invalid"] == [0]:
        return "invalid"
    return "other"


def _checks(parts):
    checks = {}
    for number, stage in enumerate(parts, 1):
        for group, minimum in (("tests", 5), ("public", 1)):
            namespace = {}
            exec(compile(stage[group], f"stage{number}.{group}", "exec"), namespace)
            names = [name for name in namespace if name.startswith("test_")]
            assert len(names) >= minimum
            for name in names:
                assert name.startswith(f"test_s{number}_") and name not in checks
                checks[name] = (group, namespace[name])
    return checks


def _run(history, sources, checks, *, observe=False):
    app = ModuleType("app")
    app.__path__ = []
    app.preview = _preview
    with patch.dict(sys.modules, {"app": app}):
        for number, source in enumerate(sources, 1):
            stage = ModuleType(f"app.stage{number}")
            setattr(app, f"stage{number}", stage)
            sys.modules[stage.__name__] = stage
            exec(compile(source, stage.__name__, "exec"), vars(stage))

        failures = Counter()
        for group, check in checks.values():
            try:
                check()
            except AssertionError:
                failures[group] += 1
        passed = _extra(app, history)
        return failures, passed, _subclass(app) if observe else None


def diagnose():
    if not __debug__:
        raise RuntimeError("The generated checks require assertions")
    controls = {"reference": Counter(), "alternative": Counter()}
    counts = Counter()
    mutants = {}
    for parent, suffix in product(PARENTS, CONTINUATIONS):
        history = parent + suffix
        parts = [build(history[:n]) for n in range(1, len(history) + 1)]
        checks = _checks(parts)
        counts[f"stage{len(history)}_histories"] += 1
        for kind, totals in controls.items():
            sources = [part[kind] for part in parts]
            failures, passed, status = _run(history, sources, checks, observe=True)
            assert not failures and all(passed.values()), (history, kind)
            totals.update(group for group, _ in checks.values())
            totals["histories"] += 1
            totals["extra"] += len(passed)
            totals[f"str_subclass_{status}"] += 1

        original = [part["reference"] for part in parts]
        wrong = original[:-1] + [parts[-1]["wrong"]]
        failures, _, _ = _run(history, wrong, checks)
        assert failures["tests"] > 0, history
        counts["known_wrong_detected"] += 1

        for name, number, before, after in _mutations(history):
            changed = original.copy()
            source = changed[number - 1]
            assert source.count(before) == 1, (name, history)
            changed[number - 1] = source.replace(before, after)
            failures, passed, _ = _run(history, changed, checks)
            assert not passed[name], (name, history)
            tally = mutants.setdefault(name, Counter())
            tally["histories"] += 1
            tally["passes_hidden"] += int(not failures["tests"])
            tally["passes_public"] += int(not failures["public"])
            tally["passes_both_fails_extra"] += int(not failures and not passed[name])

    return {
        "scope": "generated stage checks with fixture preview",
        "parents": PARENTS,
        "continuations": CONTINUATIONS,
        "counts": counts,
        "controls": controls,
        "mutants": mutants,
    }


if __name__ == "__main__":
    try:
        report = diagnose()
    except Exception as error:
        # Keep template source and fixture values out of the job output.
        print(json.dumps({"error": type(error).__name__}))
        raise SystemExit(1) from None
    print(json.dumps(report, sort_keys=True))
