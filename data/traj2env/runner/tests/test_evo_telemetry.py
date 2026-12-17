"""Check generated telemetry stages independently of the offline container controls."""

import ast
import json
import sys
from copy import deepcopy
from itertools import product
from random import Random
from types import ModuleType
from unittest.mock import patch

import pytest

from atlas.evolution.telemetry import build


def _preview(attributes, body, operations):
    """In-memory model of the original API, restricted to the evolved input domain."""
    if operations is None:
        operations = {}
    if not isinstance(operations, dict):
        raise ValueError  # noqa: TRY004 - preview specifies ValueError for this input.
    if set(operations) - {"attributes", "log_body"}:
        raise ValueError
    notes = []
    projected = {}
    for key, raw in (("attributes", attributes), ("log_body", body)):
        rule = operations.get(key, (raw, []))
        if not isinstance(rule, (list, tuple)) or len(rule) != 2:
            raise ValueError
        shown, tags = rule
        if not isinstance(tags, list) or any(not isinstance(x, str) for x in tags):
            raise ValueError
        projected[key] = shown
        notes.extend(tags)
    attrs = dict(projected["attributes"] or {})
    if notes:
        attrs["notes"] = json.dumps(notes)
    return {
        "same": not operations,
        "attributes": attrs,
        "body": projected["log_body"],
        "original": [attributes, body],
        "calls": ["attributes", "log_body"],
        "label": "day",
    }


@pytest.mark.parametrize("history", ["", "abc", "aaaabaa", "x", 1, None, "ba\n"])
def test_bad_history(history):
    with pytest.raises(ValueError):
        build(history)


def _check(history, kind):
    is_counterexample = kind in ("wrong", "sibling")
    source = history
    if kind == "sibling":
        source = history[:-1] + ("b" if history[-1] == "a" else "a")
    app = ModuleType("app")
    app.__path__ = []
    app.preview = _preview
    with patch.dict(sys.modules, {"app": app}):
        for stage in range(1, len(history) + 1):
            mod = ModuleType(f"app.stage{stage}")
            setattr(app, f"stage{stage}", mod)
            sys.modules[mod.__name__] = mod
            version = "reference" if is_counterexample else kind
            if kind == "wrong" and stage == len(history):
                version = "wrong"
            code = build(source[:stage])[version]
            exec(compile(code, mod.__name__, "exec"), vars(mod))  # noqa: S102 - local author templates only
        records = {}
        for group in ("tests", "public"):
            checks = {}
            exec(compile(build(history)[group], group, "exec"), checks)  # noqa: S102 - local author templates only
            names = [k for k in checks if k.startswith("test_")]
            assert len(names) >= (5 if group == "tests" else 1)
            assert all(name.startswith(f"test_s{len(history)}_") for name in names)
            for name in names:
                assert name not in records
                try:
                    checks[name]()
                    records[name] = True
                except AssertionError:
                    if not is_counterexample:
                        raise
                    records[name] = False
            if is_counterexample and group == "tests":
                assert 0 < sum(records.values()) < len(names), records
    return app


@pytest.mark.parametrize(
    "history",
    ["".join(seq) for depth in range(1, 7) for seq in product("ab", repeat=depth)],
)
def test_telemetry(history):
    stage = build(history)
    assert stage == build(history)
    assert set(stage) == {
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
    assert all(isinstance(x, str) and x.strip() for x in stage.values())
    assert len({stage[k] for k in ("reference", "alternative", "wrong", "stub")}) == 4
    ast.parse(stage["stub"])
    first = _check(history, "reference")
    second = _check(history, "alternative")
    _check(history, "wrong")
    _check(history, "sibling")
    if len(history) == 6:
        _compare_windows(first, second)


def _compare_windows(first, second):
    """Stress independent implementations with the same clock-free event sequences."""
    picker = Random(713)

    def event():
        key = picker.choice("abcdefghijklmnop")
        attrs = {
            "priority": picker.choice([0, 4, 6, 9, False]),
            "route": picker.choice(
                ["x", ["x", "y"], ["q", "x"], "y", "z", "bad", ["x", None]]
            ),
        }
        body = picker.choice(["", "ä", "✨", "abc", "some\ntext"])
        operations = picker.choice(
            [
                None,
                {},
                {"attributes": [None, ["scrub"]]},
                {"log_body": ["é", []]},
                {"log_body": ("", ["a"])},
                {"log_body": ["masked", 8]},
            ]
        )
        return key, attrs, body, operations

    def budgets():
        return {"East": picker.randrange(18), "West": picker.randrange(12)}

    for _ in range(16):
        events = [event() for _ in range(25)]
        fresh = [event() for _ in range(12)]
        channels = {"default": "West", "x": "West", "y": "East", "z": "East"}
        previous, current = budgets(), budgets()
        limit = picker.randrange(1, 10)
        receipts = [
            (
                picker.randrange(-1, 5),
                picker.randrange(4),
                picker.choice(["ok", "retry", "drop", "unknown"]),
            )
            for _ in range(23)
        ]
        args = (events, channels, previous, limit, receipts, fresh, current)
        snapshot = deepcopy(args)
        for depth, method, n in [
            (1, "project", 1),
            (2, "route", 2),
            (3, "admit", 3),
            (4, "pack", 4),
            (5, "settle", 5),
            (6, "rollover", 7),
        ]:
            a, b = [
                getattr(getattr(mod, f"stage{depth}"), method)(*args[:n])
                for mod in (first, second)
            ]
            assert a == b
            assert args == snapshot
            if depth == 5:
                ids = [
                    v
                    for name in (
                        "oversize",
                        "waiting",
                        "delivered",
                        "dropped",
                        "conflict",
                        "retry",
                    )
                    for v in a[name]
                ]
                ids.extend(i for i, _ in a["blocked"])
                assert len(set(ids)) == len(ids)
                assert len(ids) + len(a["rejected"]) == len(events)
            if depth == 6:
                admission = a["admission"]
                for dest, cap in current.items():
                    spent = sum(
                        len(row[3].encode()) + 1
                        for row in admission["admitted"]
                        if row[1] == dest
                    )
                    assert spent <= cap
                    assert admission["remaining"][dest] == cap - spent


@pytest.mark.parametrize("branch", ["a", "b"])
@pytest.mark.parametrize("kind", ["reference", "alternative"])
def test_rollover_equal_priorities(branch, kind):
    """Equal projected attributes can differ in the types checked by routing."""
    app = _check("aaaaa" + branch, kind)
    for old_priority, new_priority in ((0, False), (1, True), (7, 7.0)):
        rows = [("a", {"priority": old_priority}, "v", None)]
        incoming = [("a", {"priority": new_priority}, "v", None)]
        assert rows == incoming
        for previous_capacity in (0, 2):  # waiting and retry
            result = app.stage6.rollover(
                rows,
                {"default": "D"},
                {"D": previous_capacity},
                2,
                [],
                incoming,
                {"D": 2},
            )
            assert result["suppressed"] == result["rejected"] == []
            window = result["admission"]
            if branch == "a":
                assert window["blocked"] == [("a", "priority")]
                assert not window["admitted"]
            else:
                assert window["admitted"] == [("a", "D", old_priority, "v")]
                assert type(window["admitted"][0][2]) is int
                assert not window["blocked"]
