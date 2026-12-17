"""Check generated queue stages across every possible score-selected ancestry."""

import ast
import sys
from copy import deepcopy
from functools import lru_cache
from itertools import product
from types import ModuleType
from unittest.mock import patch

import pytest

from atlas.evolution.queue import build


def _preview(policies, queue, sent_ms, clocks):
    return [sent_ms / 1000 + policies[queue] > now for now in clocks]


@lru_cache(maxsize=256)
def _compiled(source):
    return compile(source, "<queue>", "exec")


def _activate(app, stage, source):
    module = ModuleType(f"app.{stage}")
    setattr(app, stage, module)
    sys.modules[module.__name__] = module
    exec(_compiled(source), module.__dict__)  # noqa: S102 - Only local author fixtures.


def _checks(stage, data):
    names = set()
    tests = {}
    for section, limit in (("tests", 5), ("public", 1)):
        local = {}
        exec(_compiled(data[section]), local)  # noqa: S102 - Only local test fixtures.
        found = {k: v for k, v in local.items() if k.startswith("test_")}
        assert len(found) >= limit and not names.intersection(found)
        assert all(k.startswith(f"test_s{stage}_") for k in found)
        names.update(found)
        tests[section] = found
    return tests


def _verify(history):
    app = ModuleType("app")
    app.__path__ = []
    app.preview = _preview
    current = build(history)
    depth = len(history)
    stage = f"stage{depth}"
    assert set(current) == {
        "title",
        "summary",
        "contract",
        "stub",
        "reference",
        "alternative",
        "wrong",
        "tests",
        "public",
    }
    assert len({current[k] for k in ("stub", "reference", "alternative", "wrong")}) == 4
    assert all(current.values())
    assert current == build(history)
    for section in ("reference", "alternative", "wrong", "stub"):
        ast.parse(current[section])
    with patch.dict(sys.modules, {"app": app}):
        _activate(app, stage, current["stub"])
        tests = _checks(depth, current)
        samples = []
        for role in ("alternative", "reference"):
            for n in range(1, depth + 1):
                _activate(app, f"stage{n}", build(history[:n])[role])
            for section in tests.values():
                for check in section.values():
                    check()
            if depth == 6:
                samples.append(_exercise_chain(app))
        if samples:
            assert samples[0] == samples[1], history
        _activate(app, stage, current["wrong"])
        failures = []
        for name, check in tests["tests"].items():
            try:
                check()
            except AssertionError:
                failures.append(name)
        assert 0 < len(failures) < len(tests["tests"]), (history, failures)


@pytest.mark.parametrize("depth", range(1, 7))
def test_queue_histories(depth):
    for choices in product("ab", repeat=depth):
        _verify("".join(choices))


@pytest.mark.parametrize("history", ("", "aabcc", "aaaaaaa", "B", "a\n", 4))
def test_queue_history_error(history):
    with pytest.raises(ValueError):
        build(history)


@pytest.mark.parametrize("history", ("aaa", "aab"))
@pytest.mark.parametrize("role", ("reference", "alternative"))
def test_settlement_documents_raw_inputs_and_limits(history, role):
    contract = " ".join(build(history)["contract"].split())
    assert "A send timestamp `sent_ms` can be negative or fractional" in contract
    assert "`dispatch` computes the stage 1 snapshot from those raw records" in contract
    assert "`dispatch(policies, records, now, limits, capacity)` with all five arguments unchanged" in contract
    app = ModuleType("app")
    app.__path__ = []
    app.preview = _preview
    with patch.dict(sys.modules, {"app": app}):
        for i in range(1, 4):
            _activate(app, f"stage{i}", build(history[:i])[role])
        earlier = ("left", "m", -500)
        other = ("right", "n", 0)
        rows = [("left", "m", -750), earlier, other, ("left", "future", 500), ("unknown", "k", 0)]
        args = ({"left": 1, "right": 1}, rows, 0.25, {"left": 0}, 3)
        assert app.stage2.dispatch(*args) == dict(sent=[other], deferred=[earlier], remaining=2)
        assert app.stage3.settle(*args, [("left", "m", "ack")]) == dict(
            decisions=[(other, "retry")], deferred=[earlier], ignored=1
        )


def test_replay_disjoint_counts_clarification_is_scoped_to_aaba():
    clarification = "The `rejected` and `duplicates` counts are disjoint."
    for choices in product("ab", repeat=4):
        history = "".join(choices)
        contract = " ".join(build(history)["contract"].split())
        assert (clarification in contract) == (history == "aaba")
        assert ("sent_ms / 1000 > now" in contract) == (history == "aaba")


@pytest.mark.parametrize("history", ("aaa", "aab", "aba", "abb"))
def test_settlement_must_preserve_limits(history):
    """Previously all settlement cases let an implementation discard limits."""
    call = "dispatch(policies, records, now, limits, capacity)"
    _verify_mutant(history, "queue_limit", [(call, call.replace("limits", "{}"))])


@pytest.mark.parametrize(
    ("depth", "case", "edits"),
    [
        (4, "fresh_caps", [("rows, now, limits, capacity, receipts)", "rows, now, {}, capacity, receipts)")]),
        (
            5,
            "every_retry",
            [
                ("known = set()", "known = Counter()"),
                ("known.add(row)", "known[row] += 1"),
                ("weights[q] += cost", "weights[q] += cost if known[row] < 3 else 0"),
            ],
        ),
        (
            6,
            "cost_before_name",
            [
                ("neg, lost, due, names =", "neg, lost, names, due ="),
                ("min((a, loss, d, p)", "min((a, loss, p, d)"),
            ],
        ),
        (6, "three_batches", [("credit in batches:", "credit in batches[:2]:")]),
    ],
)
def test_queue_later_stages_reject_shortcuts(depth, case, edits):
    for suffix in product("ab", repeat=depth - 1):
        _verify_mutant("a" + "".join(suffix), case, edits)


def _verify_mutant(history, case, edits):
    """Only the appended case should reject this specific shortcut."""
    app = ModuleType("app")
    app.__path__ = []
    app.preview = _preview
    depth = len(history)
    stage = build(history)
    mutant = stage["reference"]
    for original, replacement in edits:
        assert mutant.count(original) == 1
        mutant = mutant.replace(original, replacement)
    tests = _checks(depth, stage)
    regression = tests["tests"].pop(f"test_s{depth}_{case}")
    with patch.dict(sys.modules, {"app": app}):
        for i in range(1, depth):
            _activate(app, f"stage{i}", build(history[:i])["reference"])
        _activate(app, f"stage{depth}", mutant)
        for group in tests.values():
            for check in group.values():
                check()
        with pytest.raises(AssertionError):
            regression()
        for role in ("reference", "alternative"):
            _activate(app, f"stage{depth}", stage[role])
            regression()


def _exercise_chain(app):
    """Check conservation and agreement through all six stages on unseen traffic."""
    policies = {"priority": 1.25, "standard": 4, "canceled": 0}
    rows = [
        ("priority", "m", 0),
        ("priority", "m", 500),
        ("standard", "m", 250),
        ("priority", "z", 1000),
        ("canceled", "u", 1000),
        ("standard", "x", 500),
        ("standard", "y", 750),
        ("standard", "x", 500),
        ("unknown", "x", 0),
        ("standard", "", 500),
    ]
    ticks = [
        (1, 3, [("priority", "z", "ack"), ("priority", "z", "drop")]),
        (1.5, 2, [("standard", "x", "ack"), ("priority", "m", "retry")]),
        (2, 4, [("standard", "m", "ack"), ("standard", "x", "drop")]),
        (4.5, 5, [("standard", "y", "ack"), ("standard", "y", "retry")]),
    ]
    rates = {"standard": (9, 3), "priority": (15, 5), "canceled": (0, 0)}
    plans = {"quick": ({}, 1), "paced": ({"standard": 1}, 3), "bulk": ({}, 2)}
    state = (policies, rows, ticks, rates, plans)
    saved = deepcopy(state)
    samples = []
    for limits, attempts in plans.values():
        args = (policies, rows, limits, ticks, attempts)
        run = app.stage4.run(*args)
        assert len(run["dispatches"]) == len(ticks)
        for sent, (_, capacity, _) in zip(run["dispatches"], ticks, strict=True):
            assert len(sent) <= capacity
            assert len(sent) == len(set(sent))
            for q, limit in limits.items():
                assert sum(r[0] == q for r in sent) <= limit
        for credit in [0, 11, 100]:
            bill = app.stage5.invoice(*args, rates, credit)
            assert bill["acked"] + bill["lost"] + bill["pending"] + run[
                "duplicates"
            ] == len(rows)
            assert sum(row[1] for row in bill["lines"]) == sum(
                map(len, run["dispatches"])
            )
            assert (
                sum(row[2] for row in bill["lines"])
                == bill["due"] + credit - bill["unused"]
            )
            assert 0 <= bill["unused"] <= credit
            assert all(
                gross >= applied >= 0 and net == gross - applied
                for _, _, gross, applied, net in bill["lines"]
            )
            samples.append((run, bill))
    batches = [(policies, rows, ticks, rates, c) for c in [4, 11, 2]]
    for budget in [0, 55, 130, 1000]:
        plan = app.stage6.choose(batches, plans, budget)
        if plan is not None:
            assert len(plan["plans"]) == len(batches)
            assert 0 <= plan["due"] <= budget
        samples.append(plan)
    assert state == saved
    return samples
