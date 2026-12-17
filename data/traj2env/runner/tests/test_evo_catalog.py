"""Exhaustive paths for the local catalog author, with a pure process-local preview."""

from __future__ import annotations

import sys
from itertools import product
from types import ModuleType

import pytest

from atlas.evolution.catalog import build


def _preview(old, fresh, updates, available):
    # The documented pure value projection. Never load a dataset solution here.
    if available:
        outcome = bool(set(fresh) & {n for kind, n in updates if kind == "add"})
    else:
        outcome = {
            "unknown": "Commit failed and the table could not be refreshed to check whether it landed: catalog offline",
            "cause": "OSError",
        }
    return {"refreshes": 1, "outcome": outcome}


def _load(monkeypatch, app, depth, program):
    name = f"app.stage{depth}"
    module = ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    setattr(app, f"stage{depth}", module)
    exec(compile(program, name, "exec"), module.__dict__)  # noqa: S102 - only local author templates


def _check_shortcut(patch, app, history, stage, current):
    """These mutants pass the previous suite, including its replay and example."""
    depth = len(history)
    if history == "aabab":
        old = "active = attempts"
        assert stage["reference"].count(old) == 1
        mutant = stage["reference"].replace(old, "active, lanes = attempts, {}")
        _load(patch, app, depth, mutant)
        broken = set()
        for label, check in current.items():
            try:
                check()
            except AssertionError:
                broken.add(label)
        assert broken == {"test_s5_lane_order", "test_s5_lane_backfill"}
        return
    if depth == 3:
        name = "test_s3_missing_before_closed"
        old = "check = list(requires.get(ticket, []))"
        new = old + "[-1:]"
    elif depth == 4:
        name = "test_s4_defer_in_worklist_order"
        old = "for t, _, _ in waiting if t not in assigned"
        new = "for t, _, _ in priority if t not in assigned"
    elif depth == 6 and history[-1] == "b":
        name = "test_s6_nonconsecutive_agreement"
        old = "pair = ticket, kind"
        new = (
            'votes.pop((ticket, "cancel" if kind == "done" else "done"), None)\n'
            "        pair = ticket, kind"
        )
    else:
        return
    assert stage["reference"].count(old) == 1
    _load(patch, app, depth, stage["reference"].replace(old, new))
    for label, check in current.items():
        if label != name:
            check()
    with pytest.raises(AssertionError):
        current[name]()


@pytest.mark.parametrize("depth", range(1, 7))
def test_catalog_paths(depth):
    starters = set()
    for decisions in product("ab", repeat=depth):
        history = "".join(decisions)
        nodes = [build(history[:d]) for d in range(1, depth + 1)]
        stage = nodes[-1]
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
        assert (
            len({stage[k] for k in ("stub", "reference", "alternative", "wrong")}) == 4
        )
        assert "Example" in stage["contract"]
        starters.add(tuple(node["contract"] for node in nodes))

        namespace = {}
        program = "\n\n".join(node[k] for node in nodes for k in ("tests", "public"))
        exec(compile(program, f"{history}/checks", "exec"), namespace)  # noqa: S102 - own generated tests
        checks = {k: v for k, v in namespace.items() if k.startswith("test_")}
        assert len(checks) == program.count("def test_")
        current = {k: v for k, v in checks.items() if k.startswith(f"test_s{depth}_")}
        assert len(current) >= 6

        # Keep the generated app package isolated from imports in the controller.
        with pytest.MonkeyPatch.context() as patch:
            app = ModuleType("app")
            app.preview = _preview
            patch.setitem(sys.modules, "app", app)
            for n, node in enumerate(nodes, 1):
                _load(patch, app, n, node["stub"])
            with pytest.raises(NotImplementedError):
                current[f"test_s{depth}_example"]()
            for version in ("alternative", "reference"):
                for n, node in enumerate(nodes, 1):
                    _load(patch, app, n, node[version])
                for name, check in checks.items():
                    try:
                        check()
                    except AssertionError as exc:
                        raise AssertionError((history, version, name)) from exc

            # This mutant changes only the newest stage, leaving the ancestral
            # reference files in place. It must run and pass some cases but fail others.
            _load(patch, app, depth, stage["wrong"])
            broken = set()
            for name, check in current.items():
                try:
                    check()
                except AssertionError:
                    broken.add(name)
            assert broken - {f"test_s{depth}_example"}, history
            assert broken < set(current), history
            _check_shortcut(patch, app, history, stage, current)
    assert len(starters) == 2**depth


@pytest.mark.parametrize("invalid", ["", "A", "abc", "abbbaba", "../", None, 7])
def test_catalog_rejects_invalid_path(invalid):
    with pytest.raises(ValueError):
        build(invalid)
