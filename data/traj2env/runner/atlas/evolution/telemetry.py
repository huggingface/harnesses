"""Tasksmith Track 2 stages for the Atlas telemetry redaction workflow."""

from __future__ import annotations

import re
from textwrap import dedent


def _text(block: str) -> str:
    return dedent(block).strip() + "\n"


def _stage(
    title: str,
    summary: str,
    contract: str,
    signature: str,
    reference: str,
    alternative: str,
    wrong: str,
    tests: str,
    public: str,
) -> dict[str, str]:
    return {
        "title": title,
        "summary": summary,
        "contract": f"# {title}\n\n" + _text(contract),
        "stub": f'def {signature}:\n    """{summary}"""\n    raise NotImplementedError\n',
        "reference": _text(reference),
        "alternative": _text(alternative),
        "wrong": _text(wrong),
        "tests": _text(tests),
        "public": _text(public),
    }


def _project(strict: bool) -> dict[str, str]:
    title = (
        "Conflicting redelivery quarantine" if strict else "Redelivery reconciliation"
    )
    summary = (
        "Quarantine conflicting projected copies while coalescing identical redeliveries."
        if strict
        else "Reconcile redeliveries by keeping the first valid projection of each event."
    )
    rules = (
        "Compare valid copies of each id by Python equality of their projected "
        "(attributes, body) pairs. If any pair differs, reject **all** valid copies "
        "of that id as `conflict`, including the first. Otherwise keep the first valid "
        "copy and reject other valid copies as `repeat`."
        if strict
        else "Keep the first valid copy of each id. Reject all later valid copies "
        "of that id as `repeat`, even if their projected values differ."
    )
    example = (
        '{"records": [], "rejected": [(0, "conflict"), (1, "policy"), (2, "conflict")]}'
        if strict
        else '{"records": [("x", {}, 1)], "rejected": [(1, "policy"), (2, "repeat")]}'
    )
    contract = f"""
        `app.stage1.project(events)` accepts a list of tuples
        `(id, attributes, body, operations)`. IDs are nonempty strings, compared
        exactly. Project each event according to the original `app.preview` contract.
        Attribute replacements are dicts or None. An invalid policy rejects just
        that occurrence as `policy`, even on a repeated id. Exclude it from matching.

        {rules}

        Return exactly `{{"records": [(id, attributes, body), ...], "rejected": [(index, reason), ...]}}`.
        Records contain only projected fields including any serialized notes.
        Each input contributes exactly once. Order both lists by original zero-based
        index, never by id or the time a conflict was discovered. Leave all inputs
        unmodified. Calls are independent.

        For `[("x", None, 1, None), ("z", {{}}, 2, 0), ("x", {{}}, 3, {{}})]`
        return `{example}`.
    """
    reference = """
        from app import preview


        def project(events):
            kept = {}
            rejected = {}
            conflicts = set()
            for index, (key, attrs, body, operations) in enumerate(events):
                try:
                    result = preview(attrs, body, operations)
                except ValueError:
                    rejected[index] = "policy"
                    continue
                row = (key, result["attributes"], result["body"])
                if key not in kept:
                    kept[key] = (index, row)
                else:
                    rejected[index] = "repeat"
                    if STRICT and row != kept[key][1]:
                        conflicts.add(key)
            if conflicts:
                for index, (key, *_) in enumerate(events):
                    if key in conflicts and rejected.get(index) != "policy":
                        rejected[index] = "conflict"
            records = [row for key, (_, row) in kept.items() if key not in conflicts]
            return {"records": records, "rejected": sorted(rejected.items())}
    """
    alternative = """
        from app import preview


        def project(events):
            groups = {}
            errors = []
            for pos, (key, *params) in enumerate(events):
                try:
                    item = preview(*params)
                except ValueError:
                    errors.append((pos, "policy"))
                else:
                    groups.setdefault(key, []).append((pos, item["attributes"], item["body"]))
            selected = []
            for key, copies in groups.items():
                first = copies[0]
                if STRICT and any(row[1:] != first[1:] for row in copies[1:]):
                    errors.extend((pos, "conflict") for pos, _, _ in copies)
                else:
                    selected.append((key, *first[1:]))
                    errors.extend((pos, "repeat") for pos, _, _ in copies[1:])
            return {"records": selected, "rejected": sorted(errors)}
    """
    wrong = """
        from app import preview


        def project(events):
            records, rejected, seen = [], [], set()
            for i, (key, *values) in enumerate(events):
                if key in seen:
                    rejected.append((i, "repeat"))
                    continue
                seen.add(key)
                try:
                    item = preview(*values)
                except ValueError:
                    rejected.append((i, "policy"))
                else:
                    records.append((key, item["attributes"], item["body"]))
            return {"records": records, "rejected": rejected}
    """
    tests = """
        def test_s1_empty_and_order():
            from app.stage1 import project
            assert project([]) == {"records": [], "rejected": []}
            rows = [("z", None, None, None), ("a", {"n": 3}, [1], {})]
            assert project(rows) == {"records": [("z", {}, None), ("a", {"n": 3}, [1])], "rejected": []}


        def test_s1_invalid_retries():
            from app.stage1 import project
            bad = {"log_body": ["X", [9]]}
            rows = [("z", {}, "bad", bad), ("b", None, 0, {}), ("z", {}, "ok", None),
                    ("z", {}, "secret", {"typo": [0, []]}), ("b", {}, 0, None)]
            assert project(rows) == {"records": [("b", {}, 0), ("z", {}, "ok")],
                                     "rejected": [(0, "policy"), (3, "policy"), (4, "repeat")]}


        def test_s1_equality_after_projection():
            from app.stage1 import project
            mask = {"attributes": [None, ["k"]], "log_body": (["safe"], ["v"])}
            rows = [("x", {"secret": 2}, "private", mask), ("x", None, 4, mask)]
            assert project(rows) == {"records": [("x", {"notes": '["k", "v"]'}, ["safe"])],
                                     "rejected": [(1, "repeat")]}


        def test_s1_conflicting_body():
            from app.stage1 import project
            rows = [("q", None, 2, None), ("u", {}, 1, None), ("q", {}, 2, {}),
                    ("q", None, 2, []), ("q", None, 3, None), ("u", {}, 1, {})]
            assert project(rows) == BODY_CASE


        def test_s1_conflicting_notes():
            from app.stage1 import project
            rows = [("k", None, 1, {"log_body": ["x", ["n"]]}),
                    ("k", {}, 2, {"log_body": ["x", []]})]
            assert project(rows) == NOTE_CASE


        def test_s1_no_state_changes():
            from copy import deepcopy
            from app.stage1 import project
            attrs = {"nested": ["raw"]}
            rows = [("A", attrs, [1], {"attributes": [{"tag": 3}, ["seen"]]}),
                    ("a", attrs, [1], None)]
            snapshot = deepcopy(rows)
            expected = {"records": [("A", {"tag": 3, "notes": '["seen"]'}, [1]), ("a", attrs, [1])],
                        "rejected": []}
            assert project(rows) == expected
            assert project(rows) == expected
            assert rows == snapshot
    """
    body_case = (
        {
            "records": [("u", {}, 1)],
            "rejected": [
                (0, "conflict"),
                (2, "conflict"),
                (3, "policy"),
                (4, "conflict"),
                (5, "repeat"),
            ],
        }
        if strict
        else {
            "records": [("q", {}, 2), ("u", {}, 1)],
            "rejected": [(2, "repeat"), (3, "policy"), (4, "repeat"), (5, "repeat")],
        }
    )
    note_case = (
        {"records": [], "rejected": [(0, "conflict"), (1, "conflict")]}
        if strict
        else {"records": [("k", {"notes": '["n"]'}, "x")], "rejected": [(1, "repeat")]}
    )
    public = """
        def test_s1_public_retries():
            from app.stage1 import project
            rows = [("x", None, 1, None), ("z", {}, 2, 0), ("x", {}, 3, {})]
            assert project(rows) == EXAMPLE


        def test_s1_public_projection():
            from app.stage1 import project
            rows = [("a", {}, "raw", {"log_body": ["masked", []]}), ("a", {}, "masked", None)]
            assert project(rows) == {"records": [("a", {}, "masked")], "rejected": [(1, "repeat")]}
    """
    if strict:
        # Clarify only the ungraded B child. The accepted A material stays fixed.
        contract += """
        The output for an empty list is exactly `{"records": [], "rejected": []}`.
        The rejection reasons are literal strings. Apply them in this order.

        1. `policy` applies to every row where preview raises ValueError.
           This includes an unknown operation key, a nonmapping operations
           value, or a malformed rule or note. In particular `operations=[]`
           and `operations=0` must produce `policy`. The only valid operations
           inputs are None and a dict satisfying the original schema. An empty
           dict is valid. A policy error applies only to its own index.
        2. `conflict` applies to all valid rows for an id with two or more
           different projected values, even if some of those copies agree.
        3. `repeat` applies to every valid copy after the first when all
           projected values for an id are equal.

        Copy the projected attribute map and body from the public preview
        result. None attributes yield an empty map before notes. Compare
        the entire map, including its original or replacement keys and the
        exact serialized `notes` value when present. Compare projected
        values even when the original input bodies or policies differ.
        Resolve each id independently. Combine all rejection reasons for all
        ids in one list sorted by ascending original input index.
        """
        # Extend the ordering examples to interleave repeated and conflicting
        # ids. Keep every earlier assertion and the independently varied cases.
        tests = tests.replace(
            "\n\n        def test_s1_invalid_retries():",
            """
            mixed = rows + [("a", {"n": 3}, [1], None), ("z", {}, 4, {}),
                            ("b", {}, "x", None), ("a", {"n": 3}, [1], {})]
            assert project(mixed) == {
                "records": [("a", {"n": 3}, [1]), ("b", {}, "x")],
                "rejected": [(0, "conflict"), (2, "repeat"), (3, "conflict"), (5, "repeat")],
            }


        def test_s1_invalid_retries():""",
        )
        tests = tests.replace(
            "            assert project(rows) == BODY_CASE",
            """            assert project(rows) == BODY_CASE
            interleaved = rows + [("u", {}, 9, {}), ("q", {}, 2, None),
                                  ("v", {}, 3, []), ("v", {}, 3, None)]
            assert project(interleaved) == {
                "records": [("v", {}, 3)],
                "rejected": [(0, "conflict"), (1, "conflict"), (2, "conflict"),
                             (3, "policy"), (4, "conflict"), (5, "conflict"),
                             (6, "conflict"), (7, "conflict"), (8, "policy")],
            }""",
        )
        tests += """

        def test_s1_values_vary_with_projection():
            from app.stage1 import project
            for number in range(7):
                key = "evt" + str(number)
                attrs = {"tag": number}
                original = (key, attrs, number, None)
                same = (key, attrs, -1, {"log_body": [number, []]})
                other = (key, attrs, number + 1, {})
                survivor = ("next", {}, number, None)
                assert project([original, same, survivor]) == {
                    "records": [(key, attrs, number), ("next", {}, number)],
                    "rejected": [(1, "repeat")],
                }
                assert project([original, same, survivor, other]) == {
                    "records": [("next", {}, number)],
                    "rejected": [(0, "conflict"), (1, "conflict"), (3, "conflict")],
                }
        """
    return _stage(
        title,
        summary,
        contract,
        "project(events)",
        reference.replace("STRICT", str(strict)),
        alternative.replace("STRICT", str(strict)),
        wrong,
        tests.replace("BODY_CASE", repr(body_case)).replace(
            "NOTE_CASE", repr(note_case)
        ),
        public.replace("EXAMPLE", example),
    )


def build(history: str) -> dict[str, str]:
    """Return the next stage for a previously selected sequence plus its proposed child."""
    if not isinstance(history, str) or not re.fullmatch("[ab]{1,6}", history):
        raise ValueError("Expected one to six choices a or b")
    if len(history) == 1:
        return _project(history == "b")
    return (_route, _admit, _pack, _settle, _rollover)[len(history) - 2](history)


def _route(history: str) -> dict[str, str]:
    strict = history[-1] == "b"
    title = "Single-destination routing" if strict else "Ordered routing failover"
    summary = (
        "Reject projected events with more than one distinct routing destination."
        if strict
        else "Route each projected event to its first available destination."
    )
    policy = (
        "Block a record as `ambiguous` if its known aliases map to two or more distinct destinations. "
        "Multiple aliases naming one destination are fine."
        if strict
        else "When more than one alias matches, take the first match in the event’s list."
    )
    example = (
        '{"ready": [], "blocked": [("x", "ambiguous"), ("y", "route")], "rejected": []}'
        if strict
        else '{"ready": [("x", "D", 0, 9)], "blocked": [("y", "route")], "rejected": []}'
    )
    contract = f"""
        `app.stage2.route(events, aliases)` routes stage 1's projected records in
        order. `aliases` is a dict of nonempty strings to nonempty destination
        strings, matched exactly. Use projected attributes and body throughout.

        A missing `route` means `"default"`. Accept one alias string or a list
        of alias strings. Block as `route` if the field has a different type,
        a list contains any non-string, or no alias is known. Ignore unknown strings
        alongside known ones. {policy}

        After routing, a missing `priority` means 0. Require an integer from 0
        through 9 inclusive, excluding booleans. Block other values as `priority`.
        Return exactly `{{"ready": [(id, destination, priority, body), ...],
        "blocked": [(id, reason), ...], "rejected": stage1_rejected}}`. Each projected
        record appears once, in its list’s original order. Preserve inputs and
        keep calls independent.

        With `{{"d": "D", "e": "E"}}`, the events
        `[("x", {{"route": ["d", "e"]}}, 9, None), ("y", None, 8, {{}})]`
        give `{example}`.
    """
    reference = """
        from app.stage1 import project


        def route(events, aliases):
            batch = project(events)
            ready, blocked = [], []
            for key, attrs, body in batch["records"]:
                names = attrs.get("route", "default")
                if isinstance(names, str):
                    names = [names]
                matches = []
                if isinstance(names, list) and all(isinstance(n, str) for n in names):
                    matches = [aliases[n] for n in names if n in aliases]
                priority = attrs.get("priority", 0)
                if not matches:
                    blocked.append((key, "route"))
                elif STRICT and len(set(matches)) > 1:
                    blocked.append((key, "ambiguous"))
                elif type(priority) is not int or not 0 <= priority <= 9:
                    blocked.append((key, "priority"))
                else:
                    ready.append((key, matches[0], priority, body))
            return {"ready": ready, "blocked": blocked, "rejected": batch["rejected"]}
    """
    alternative = """
        from app.stage1 import project


        def _target(value, aliases):
            if isinstance(value, str):
                value = [value]
            if not isinstance(value, list):
                return None, "route"
            dest = None
            multiple = False
            for name in value:
                if not isinstance(name, str):
                    return None, "route"
                if name in aliases:
                    if dest is None:
                        dest = aliases[name]
                    elif aliases[name] != dest:
                        multiple = True
            if dest is None:
                return None, "route"
            if STRICT and multiple:
                return None, "ambiguous"
            return dest, None


        def route(events, aliases):
            data = project(events)
            out = {"ready": [], "blocked": [], "rejected": data["rejected"]}
            for key, attrs, body in data["records"]:
                target, problem = _target(attrs.get("route", "default"), aliases)
                level = attrs.get("priority", 0)
                if not problem and (type(level) is not int or level not in range(10)):
                    problem = "priority"
                if problem:
                    out["blocked"].append((key, problem))
                else:
                    out["ready"].append((key, target, level, body))
            return out
    """
    wrong = reference.replace(
        "for n in names if n in aliases", "for n in names[:1] if n in aliases"
    )
    conflict = (
        {"ready": [], "blocked": [], "rejected": [(0, "conflict"), (1, "conflict")]}
        if history[0] == "b"
        else {
            "ready": [("m", "primary", 0, "old")],
            "blocked": [],
            "rejected": [(1, "repeat")],
        }
    )
    tests = """
        def test_s2_no_routes():
            from app.stage2 import route
            assert route([], {}) == {"ready": [], "blocked": [], "rejected": []}
            actual = route([("x", None, "zero", {}), ("y", {}, "one", 3)], {})
            assert actual == {"ready": [], "blocked": [("x", "route")], "rejected": [(1, "policy")]}


        def test_s2_failover_and_alias_coalescing():
            from app.stage2 import route
            rows = [("x", {"route": ["offline", "b", "a", "b"], "priority": 9}, [1], {}),
                    ("z", {"route": "b"}, "last", None)]
            assert route(rows, {"a": "L", "b": "L"}) == {
                "ready": [("x", "L", 9, [1]), ("z", "L", 0, "last")], "blocked": [], "rejected": []}


        def test_s2_priority_validation():
            from app.stage2 import route
            events = [(str(i), {"priority": p}, "v", None)
                      for i, p in enumerate((True, 9.0, 0, 10, -1, 9, "2", None))]
            assert route(events, {"default": "q"}) == {
                "ready": [("2", "q", 0, "v"), ("5", "q", 9, "v")],
                "blocked": [(str(i), "priority") for i in (0, 1, 3, 4, 6, 7)], "rejected": []}


        def test_s2_precedence():
            from app.stage2 import route
            events = [(str(i), {"route": v, "priority": -1}, "v", {})
                      for i, v in enumerate(([], None, ["a", "b", 1], {}, "A", ["b", "a"]))]
            actual = route(events, {"a": "first", "b": "second", "default": "third"})
            assert actual == {"ready": [], "blocked": [(str(i), "route") for i in range(5)]
                + [("5", "PRECEDENCE")], "rejected": []}


        def test_s2_redacted_routing():
            from copy import deepcopy
            from app.stage2 import route
            rule = {"attributes": [{"route": "clean", "priority": 4}, ["p"]], "log_body": ["ok", []]}
            rows = [("z", {"route": "raw"}, "private", rule),
                    ("a", {"route": ["raw", "clean"]}, "t", None)]
            aliases = {"clean": "east", "raw": "west"}
            snapshot = deepcopy((rows, aliases))
            expected = ROUTE_CASE
            assert route(rows, aliases) == expected
            assert route(rows, aliases) == expected
            assert (rows, aliases) == snapshot


        def test_s2_inherited_redelivery():
            from app.stage2 import route
            rows = [("m", {}, "old", None), ("m", {}, "new", None)]
            assert route(rows, {"default": "primary"}) == CONFLICT_CASE
    """
    route_case = {
        "ready": [("z", "east", 4, "ok")] + ([] if strict else [("a", "west", 0, "t")]),
        "blocked": [("a", "ambiguous")] if strict else [],
        "rejected": [],
    }
    public = """
        def test_s2_public_routes():
            from app.stage2 import route
            rows = [("x", {"route": ["d", "e"]}, 9, None), ("y", None, 8, {})]
            assert route(rows, {"d": "D", "e": "E"}) == EXAMPLE


        def test_s2_public_malformed():
            from app.stage2 import route
            rows = [("a", {"route": ["d", 2]}, "txt", {}), ("b", {"priority": False}, "txt", {})]
            assert route(rows, {"d": "dest", "default": "x"})["blocked"] == [("a", "route"), ("b", "priority")]
    """
    if history[0] == "a":
        contract = (
            """
        `app.stage2.route(events, aliases)` accepts raw events as a list of
        four-tuples `(id, attributes, body, operations)`. The third field is
        a body and the fourth is always the stage 1 policy. The priority
        comes from the projected attribute map.

        Apply the stage 1 projection to the whole input first. Propagate its
        complete `rejected` list, with original indices and reasons. An
        invalid policy such as operations=3 gives `policy`. Among valid
        copies of one id keep the first and mark later copies as `repeat`.
        Only the three-field records returned by projection enter routing.

        For each projected record, return just the first applicable reason.
        A routing error, including an unknown default destination, takes
        precedence over any priority error. Only a record with a valid,
        resolved route can be blocked as `priority`. A digit string is legal
        as an id but invalid as a priority. The first field of a ready tuple
        is its id. Only an absent priority defaults to zero. Use empty lists
        for output categories with no entries.
        """
            + contract
        )
        if strict:
            contract += """
        If distinct known destinations match one list, return `ambiguous`
        before checking priority, even for an out-of-range priority.
            """
        # Write the same event lists literally so that string IDs cannot
        # be mistaken for their corresponding priority values in review.
        tests = tests.replace(
            """events = [(str(i), {"priority": p}, "v", None)
                      for i, p in enumerate((True, 9.0, 0, 10, -1, 9, "2", None))]""",
            """events = [
                ("0", {"priority": True}, "v", None),
                ("1", {"priority": 9.0}, "v", None),
                ("2", {"priority": 0}, "v", None),
                ("3", {"priority": 10}, "v", None),
                ("4", {"priority": -1}, "v", None),
                ("5", {"priority": 9}, "v", None),
                ("6", {"priority": "2"}, "v", None),
                ("7", {"priority": None}, "v", None),
            ]""",
        ).replace(
            """events = [(str(i), {"route": v, "priority": -1}, "v", {})
                      for i, v in enumerate(([], None, ["a", "b", 1], {}, "A", ["b", "a"]))]""",
            """events = [
                ("0", {"route": [], "priority": -1}, "v", {}),
                ("1", {"route": None, "priority": -1}, "v", {}),
                ("2", {"route": ["a", "b", 1], "priority": -1}, "v", {}),
                ("3", {"route": {}, "priority": -1}, "v", {}),
                ("4", {"route": "A", "priority": -1}, "v", {}),
                ("5", {"route": ["b", "a"], "priority": -1}, "v", {}),
            ]""",
        )
        assert "enumerate(" not in tests
        tests += """

        def test_s2_project_and_route_varied_inputs():
            from app.stage2 import route
            for number in range(10):
                key = "log" + str(number)
                other = "event" + str(number)
                alias = "lane" + str(number)
                target = "sink" + str(9 - number)
                shown = "ok" + str(number)
                policy = {"attributes": [{"route": ["unknown", alias], "priority": number}, []],
                          "log_body": [shown, []]}
                events = [(key, {"route": "raw"}, "raw", policy),
                          (key, {}, "skip", 3), (key, {}, "later", {}),
                          (other, {"route": [alias, "b"], "priority": -1}, "next", None)]
                assert route(events, {alias: target, "b": "second"}) == {
                    "ready": [(key, target, number, shown)],
                    "rejected": [(1, "policy"), (2, "repeat")],
                    "blocked": [(other, "PRECEDENCE")],
                }
        """
    return _stage(
        title,
        summary,
        contract,
        "route(events, aliases)",
        reference.replace("STRICT", str(strict)),
        alternative.replace("STRICT", str(strict)),
        wrong.replace("STRICT", str(strict)),
        tests.replace("ROUTE_CASE", repr(route_case))
        .replace("CONFLICT_CASE", repr(conflict))
        .replace("PRECEDENCE", "ambiguous" if strict else "priority"),
        public.replace("EXAMPLE", example),
    )


def _admit(history: str) -> dict[str, str]:
    strict = history[-1] == "b"
    title = "Priority reservations" if strict else "Per-destination byte budgets"
    summary = (
        "Reserve unused bytes after deferrals so lower priorities cannot bypass pending events."
        if strict
        else "Admit projected events within destination budgets, filling gaps with smaller events."
    )
    rule = (
        "If an event waits, **all lower priorities at that destination must wait** too. "
        "Peers of the same priority can still use the remaining bytes."
        if strict
        else "A waiting event never blocks smaller later events, even at lower priorities."
    )
    example = (
        '{"admitted": [], "waiting": ["h", "l"], "remaining": {"D": 2}, "blocked": [], "rejected": []}'
        if strict
        else '{"admitted": [("l", "D", 0, "x")], "waiting": ["h"], "remaining": {"D": 0}, "blocked": [], "rejected": []}'
    )
    contract = f"""
        `app.stage3.admit(events, aliases, capacities)` takes stage 2 inputs with
        string projected bodies and a dict of destination names to nonnegative
        integer byte budgets. A missing destination has zero budget.

        Consider the ready rows by descending priority, preserving input order
        on ties. A row costs the UTF-8 byte length of its projected body plus
        one byte for a newline. Charge its destination only if the whole row
        fits. Otherwise it waits and consumes nothing. {rule}

        Return `admitted` (unchanged ready tuples) and `waiting` (ids only),
        both in consideration order, plus `remaining` (unspent bytes for
        exactly the supplied keys) and unchanged `blocked` and `rejected` from
        routing, all in one dict. Account for each ready row once. Calls are
        independent and inputs must stay unchanged.

        With `[("l", {{}}, "x", None), ("h", {{"priority": 3}}, "aa", None)]`,
        `{{"default": "D"}}` and `{{"D": 2}}`, return `{example}`.
    """
    reference = """
        from app.stage2 import route


        def admit(events, aliases, capacities):
            lanes = route(events, aliases)
            balance = capacities.copy()
            blocked_below = {}
            accepted, waiting = [], []
            for row in sorted(lanes["ready"], key=lambda row: -row[2]):
                key, dest, priority, body = row
                cost = len(body.encode("utf-8")) + 1
                if priority < blocked_below.get(dest, 0) or cost > balance.get(dest, 0):
                    waiting.append(key)
                    if STRICT:
                        blocked_below.setdefault(dest, priority)
                else:
                    accepted.append(row)
                    balance[dest] -= cost
            return {"admitted": accepted, "waiting": waiting, "remaining": balance,
                    "blocked": lanes["blocked"], "rejected": lanes["rejected"]}
    """
    alternative = """
        from app.stage2 import route


        def admit(events, aliases, capacities):
            data = route(events, aliases)
            rows = data.pop("ready")
            admitted = []
            waiting = []
            remaining = dict(capacities)
            paused = set()
            for level in reversed(range(10)):
                misses = set()
                for row in rows:
                    key, channel, priority, message = row
                    if priority != level:
                        continue
                    new_value = remaining.get(channel, 0) - len((message + "\\n").encode())
                    if channel in paused or new_value < 0:
                        misses.add(channel)
                        waiting.append(key)
                    else:
                        remaining[channel] = new_value
                        admitted.append(row)
                if STRICT:
                    paused.update(misses)
            return dict(data, admitted=admitted, waiting=waiting, remaining=remaining)
    """
    wrong = reference.replace('len(body.encode("utf-8"))', "len(body)")
    mixed = {
        "admitted": [("p", "D", 7, "x"), ("o", "O", 2, "z")]
        + ([] if strict else [("q", "D", 0, "y")]),
        "waiting": ["h", "q"] if strict else ["h"],
        "remaining": {"D": 2 if strict else 0, "O": 0, "unused": 4},
        "blocked": [],
        "rejected": [],
    }
    routing = (
        {
            "admitted": [],
            "waiting": [],
            "remaining": {"X": 3},
            "blocked": [("i", "ambiguous")],
            "rejected": [(0, "policy")],
        }
        if history[1] == "b"
        else {
            "admitted": [("i", "X", 0, "hi")],
            "waiting": [],
            "remaining": {"X": 0},
            "blocked": [],
            "rejected": [(0, "policy")],
        }
    )
    tests = """
        def test_s3_exact_utf8_cost():
            from app.stage3 import admit
            rows = [("c", None, "é", {}), ("s", {}, "🧭", {}), ("z", None, "", {})]
            assert admit(rows, {"default": "D"}, {"D": 8}) == {
                "admitted": [("c", "D", 0, "é"), ("s", "D", 0, "🧭")],
                "waiting": ["z"], "remaining": {"D": 0}, "blocked": [], "rejected": []}


        def test_s3_fairness_by_destination():
            from app.stage3 import admit
            rows = [("q", None, "y", {}), ("h", {"priority": 7}, "abcd", None),
                    ("o", {"route": "other", "priority": 2}, "z", None),
                    ("p", {"priority": 7}, "x", None)]
            assert admit(rows, {"default": "D", "other": "O"}, {"D": 4, "O": 2, "unused": 4}) == MIXED


        def test_s3_default_deny():
            from app.stage3 import admit
            rows = [("c", {}, "", None), ("b", {"route": "e"}, "", None), ("a", {}, "", None)]
            assert admit(rows, {"default": "D", "e": "E"}, {"E": 0}) == {
                "admitted": [], "waiting": ["c", "b", "a"], "remaining": {"E": 0},
                "blocked": [], "rejected": []}


        def test_s3_inherited_routing():
            from app.stage3 import admit
            rows = [("j", {}, "x", []), ("i", {"route": ["z", "y"]}, "hi", None)]
            assert admit(rows, {"z": "X", "y": "Y"}, {"X": 3}) == ROUTING


        def test_s3_order_and_projection():
            from copy import deepcopy
            from app.stage3 import admit
            rows = [("small", {}, "x", None), ("late", {"priority": 8}, "a", {}),
                    ("earlier", {"priority": 8}, "private", {"log_body": ["x", []]}),
                    ("error", {"priority": 20}, "a", {})]
            lanes, caps = {"default": "P"}, {"P": 4}
            before = deepcopy((rows, lanes, caps))
            expected = {"admitted": [("late", "P", 8, "a"), ("earlier", "P", 8, "x")],
                        "waiting": ["small"], "remaining": {"P": 0},
                        "blocked": [("error", "priority")], "rejected": []}
            assert admit(rows, lanes, caps) == expected
            assert admit(rows, lanes, caps) == expected
            assert (rows, lanes, caps) == before


        def test_s3_budget_conservation():
            from app.stage3 import admit
            rows = [(str(i), {"priority": i % 4}, "ñ" * (i % 3), {}) for i in range(13)]
            for cap in range(24):
                result = admit(rows, {"default": "west"}, {"west": cap})
                assert 0 <= result["remaining"]["west"] <= cap
                assert sum(1 + len(r[3].encode()) for r in result["admitted"]) + result["remaining"]["west"] == cap
                assert sorted([r[0] for r in result["admitted"]] + result["waiting"]) == sorted(r[0] for r in rows)
    """
    public = """
        def test_s3_public_ceiling():
            from app.stage3 import admit
            rows = [("l", {}, "x", None), ("h", {"priority": 3}, "aa", None)]
            assert admit(rows, {"default": "D"}, {"D": 2}) == EXAMPLE


        def test_s3_public_byte_cost():
            from app.stage3 import admit
            rows = [("x", None, "ø", {}), ("y", {}, "", None)]
            out = admit(rows, {"default": "A"}, {"A": 2})
            assert out["waiting"] == ["x"]
            assert out["admitted"] == [("y", "A", 0, "")]
    """
    return _stage(
        title,
        summary,
        contract,
        "admit(events, aliases, capacities)",
        reference.replace("STRICT", str(strict)),
        alternative.replace("STRICT", str(strict)),
        wrong.replace("STRICT", str(strict)),
        tests.replace("MIXED", repr(mixed)).replace("ROUTING", repr(routing)),
        public.replace("EXAMPLE", example),
    )


def _pack(history: str) -> dict[str, str]:
    strict = history[-1] == "b"
    title = "Priority-isolated packets" if strict else "Destination packet assembly"
    summary = (
        "Pack admitted events into bounded payloads that never mix destinations or priorities."
        if strict
        else "Pack admitted events into bounded payloads, recovering space in earlier packets."
    )
    rule = (
        "Records can share a packet only if both destination and priority match."
        if strict
        else "Records with the same destination may share a packet regardless of priority."
    )
    example = (
        '[("D", ["a"], "x\\n"), ("D", ["b"], "y\\n")]'
        if strict
        else '[("D", ["a", "b"], "x\\ny\\n")]'
    )
    contract = f"""
        `app.stage4.pack(events, aliases, capacities, limit)` takes stage 3 inputs
        and a positive integer payload limit in bytes per packet. Keep stage 3’s
        `waiting`, `remaining`, `blocked` and `rejected` unchanged. Replace
        `admitted` with two lists, `packets` and `oversize`.

        Process admitted rows in their returned order. Each contributes its
        projected body followed by a single newline, even if it ends in one.
        Use UTF-8 for sizes. Put an id in `oversize` if its contribution alone
        exceeds the limit. Skip it without refund or readmission. {rule}
        Append each other contribution to the **earliest created** compatible
        packet with room, creating a packet only when needed. Each packet is
        `(destination, [ids in append order], concatenated_string)`. Preserve
        packet creation order and oversize encounter order. Never mutate inputs
        or carry state across calls.

        With `[("a", {{"priority": 2}}, "x", None), ("b", {{}}, "y", None)]`,
        `{{"default": "D"}}`, `{{"D": 8}}`, and limit 4, packets are `{example}`.
    """
    reference = """
        from app.stage3 import admit


        def pack(events, aliases, capacities, limit):
            result = admit(events, aliases, capacities)
            packets, oversize = [], []
            levels, spare = [], []
            for key, dest, priority, body in result.pop("admitted"):
                text = body + "\\n"
                size = len(text.encode())
                if size > limit:
                    oversize.append(key)
                    continue
                for i, (channel, keys, payload) in enumerate(packets):
                    if channel != dest or (STRICT and levels[i] != priority):
                        continue
                    if spare[i] >= size:
                        keys.append(key)
                        packets[i] = (dest, keys, payload + text)
                        spare[i] -= size
                        break
                else:
                    packets.append((dest, [key], text))
                    levels.append(priority)
                    spare.append(limit - size)
            return dict(result, packets=packets, oversize=oversize)
    """
    alternative = """
        from app.stage3 import admit


        def pack(events, aliases, capacities, limit):
            data = admit(events, aliases, capacities)
            bins = {}
            created, excluded = [], []
            for key, dest, priority, body in data.pop("admitted"):
                encoded = (body + "\\n").encode("utf-8")
                if len(encoded) > limit:
                    excluded.append(key)
                    continue
                group = (dest, priority if STRICT else None)
                choices = bins.setdefault(group, [])
                packet = next((p for p in choices if len(p[1]) + len(encoded) <= limit), None)
                if packet is None:
                    packet = ([], bytearray())
                    choices.append(packet)
                    created.append((dest, packet))
                packet[0].append(key)
                packet[1].extend(encoded)
            data["packets"] = [(dest, ids, payload.decode()) for dest, (ids, payload) in created]
            data["oversize"] = excluded
            return data
    """
    wrong = reference.replace(
        "in enumerate(packets):", "in reversed(list(enumerate(packets))):"
    )
    admission = (
        {
            "packets": [],
            "oversize": [],
            "waiting": ["h", "s"],
            "remaining": {"d": 2},
            "blocked": [],
            "rejected": [],
        }
        if history[2] == "b"
        else {
            "packets": [("d", ["s"], "z\n")],
            "oversize": [],
            "waiting": ["h"],
            "remaining": {"d": 0},
            "blocked": [],
            "rejected": [],
        }
    )
    priorities = (
        [("D", ["a", "z"], "1\n2\n"), ("D", ["x", "y"], "3\n4\n")]
        if strict
        else [("D", ["a", "z", "x", "y"], "1\n2\n3\n4\n")]
    )
    tests = r"""
        def test_s4_earliest_fit():
            from app.stage4 import pack
            rows = [("z", {}, "abc", None), ("p", {}, "efg", None), ("a", {}, "h", None)]
            assert pack(rows, {"default": "west"}, {"west": 10}, 6) == {
                "packets": [("west", ["z", "a"], "abc\nh\n"), ("west", ["p"], "efg\n")],
                "oversize": [], "waiting": [], "remaining": {"west": 0}, "blocked": [], "rejected": []}


        def test_s4_no_refunds():
            from app.stage4 import pack
            rows = [("x", None, "🧭", {}), ("y", None, "é", {}), ("z", None, "", None)]
            assert pack(rows, {"default": "D"}, {"D": 8}, 2) == {
                "packets": [], "oversize": ["x", "y"], "waiting": ["z"], "remaining": {"D": 0},
                "blocked": [], "rejected": []}


        def test_s4_priority_channels():
            from app.stage4 import pack
            rows = [("x", {}, "3", {}), ("a", {"priority": 4}, "1", {}),
                    ("z", {"priority": 4}, "2", {}), ("y", {}, "4", {})]
            result = pack(rows, {"default": "D"}, {"D": 8}, 8)
            assert result["packets"] == PRIORITIES


        def test_s4_exact_payloads():
            from copy import deepcopy
            from app.stage4 import pack
            rows = [("a", {"route": "w"}, "ø\n", {}), ("b", {"route": "e"}, "", {}),
                    ("c", {"route": "w"}, "private", {"log_body": ["x", []]}),
                    ("d", {}, "", {}), ("e", None, "z", 0)]
            aliases, caps = {"e": "east", "w": "west"}, {"east": 2, "west": 10}
            before = deepcopy((rows, aliases, caps))
            expected = {"packets": [("west", ["a", "c"], "ø\n\nx\n"), ("east", ["b"], "\n")],
                        "oversize": [], "waiting": [], "remaining": {"west": 4, "east": 1},
                        "blocked": [("d", "route")], "rejected": [(4, "policy")]}
            assert pack(rows, aliases, caps, 6) == expected
            assert pack(rows, aliases, caps, 6) == expected
            assert (rows, aliases, caps) == before


        def test_s4_inherited_admission():
            from app.stage4 import pack
            rows = [("s", None, "z", {}), ("h", {"priority": 1}, "large", {})]
            assert pack(rows, {"default": "d"}, {"d": 2}, 8) == ADMISSION


        def test_s4_packet_boundaries():
            from app.stage4 import pack
            rows = [(str(i), {}, "é" * i, {}) for i in range(8)]
            for limit in range(1, 13):
                result = pack(rows, {"default": "Q"}, {"Q": 100}, limit)
                assert result["oversize"] == [str(i) for i in range(8) if 1 + 2 * i > limit]
                seen = list(result["oversize"])
                for dest, ids, payload in result["packets"]:
                    assert dest == "Q" and ids
                    assert payload == "".join("é" * int(i) + "\n" for i in ids)
                    assert len(payload.encode()) <= limit
                    seen.extend(ids)
                assert sorted(seen) == [str(i) for i in range(8)]


        def test_s4_earliest_before_tightest():
            from app.stage4 import pack
            rows = [("a", {}, "ab", None), ("b", {}, "cdef", None), ("c", {}, "", None)]
            # The last newline fits both packets, but only the later one fits it exactly.
            assert pack(rows, {"default": "D"}, {"D": 9}, 6) == {
                "packets": [("D", ["a", "c"], "ab\n\n"), ("D", ["b"], "cdef\n")],
                "oversize": [], "waiting": [], "remaining": {"D": 0}, "blocked": [], "rejected": []}
    """
    public = r"""
        def test_s4_public_packets():
            from app.stage4 import pack
            rows = [("a", {"priority": 2}, "x", None), ("b", {}, "y", None)]
            assert pack(rows, {"default": "D"}, {"D": 8}, 4)["packets"] == EXAMPLE


        def test_s4_public_overflow():
            from app.stage4 import pack
            rows = [("a", None, "big", {}), ("b", {}, "x", {})]
            out = pack(rows, {"default": "D"}, {"D": 4}, 3)
            assert (out["oversize"], out["waiting"]) == (["a"], ["b"])
    """
    return _stage(
        title,
        summary,
        contract,
        "pack(events, aliases, capacities, limit)",
        reference.replace("STRICT", str(strict)),
        alternative.replace("STRICT", str(strict)),
        wrong.replace("STRICT", str(strict)),
        tests.replace("PRIORITIES", repr(priorities)).replace(
            "ADMISSION", repr(admission)
        ),
        public.replace("EXAMPLE", example),
    )


def _settle(history: str) -> dict[str, str]:
    strict = history[-1] == "b"
    title = (
        "Disputed delivery receipts" if strict else "Delivery receipt reconciliation"
    )
    summary = (
        "Quarantine a packet if its highest-version delivery receipts disagree."
        if strict
        else "Apply versioned delivery receipts to each packet and schedule missing acknowledgements for retry."
    )
    rule = (
        "If statuses disagree at that highest version, put every id of that packet in "
        "`conflict`. Repeated identical statuses agree."
        if strict
        else "If several receipts share the highest version, the last of those in input "
        "order wins. The conflict list stays empty."
    )
    example = 'put "m" in `conflict`' if strict else 'put "m" in `dropped`'
    contract = f"""
        `app.stage5.settle(events, aliases, capacities, limit, receipts)`
        extends stage 4. Each entry of the receipts list is a triple
        `(packet_index, version, status)`. Use zero-based packet creation
        indices and positive versions, both integers excluding booleans.
        A receipt is invalid for a missing packet, invalid number or status
        outside `"ok"`, `"drop"`, `"retry"`.

        Use only the **highest valid version** per packet. {rule}
        Map ok, drop and retry to `delivered`, `dropped` and `retry`
        respectively. A packet with no valid receipt goes to `retry`.

        In the stage 4 result replace `packets` with these four lists of ids,
        including `conflict`. Preserve packet order then append order within
        packets, assigning each id once. Also add `invalid`, a list of zero-based
        receipt indices in order for invalid entries only. Superseded and
        conflicting valid receipts are still valid. Preserve inputs and keep
        calls independent.

        For one packet containing "m", receipts
        `[(0, 2, "ok"), (0, 2, "drop"), (0, 1, "retry"), (1, 3, "ok")]`
        {example} and produce `invalid=[3]`.
    """
    reference = """
        from app.stage4 import pack


        def settle(events, aliases, capacities, limit, receipts):
            result = pack(events, aliases, capacities, limit)
            packets = result.pop("packets")
            statuses = {"ok": "delivered", "drop": "dropped", "retry": "retry"}
            latest = {}
            invalid = []
            for index, (packet, version, status) in enumerate(receipts):
                if (type(packet) is not int or not 0 <= packet < len(packets)
                    or type(version) is not int or version <= 0
                    or type(status) is not str or status not in statuses):
                    invalid.append(index)
                    continue
                previous, action = latest.get(packet, (0, "retry"))
                if version < previous:
                    continue
                if STRICT and version == previous and action != statuses[status]:
                    latest[packet] = (version, "conflict")
                else:
                    latest[packet] = (version, statuses[status])
            result.update(invalid=invalid, delivered=[], dropped=[], retry=[], conflict=[])
            for packet, (_, ids, _) in enumerate(packets):
                _, action = latest.get(packet, (0, "retry"))
                result[action].extend(ids)
            return result
    """
    alternative = """
        from app.stage4 import pack


        def settle(events, aliases, capacities, limit, receipts):
            decision = pack(events, aliases, capacities, limit)
            batches = decision.pop("packets")
            by_version = [{} for _ in batches]
            errors = []
            for i, (pos, v, state) in enumerate(receipts):
                if (type(pos) == int and pos in range(len(batches)) and type(v) == int
                        and v >= 1 and state in ("ok", "retry", "drop")):
                    by_version[pos].setdefault(v, []).append(state)
                else:
                    errors.append(i)
            decision.update(delivered=[], dropped=[], conflict=[], retry=[], invalid=errors)
            for batch, versions in zip(batches, by_version):
                votes = versions[max(versions)] if versions else ["retry"]
                if STRICT and len(set(votes)) > 1:
                    field = "conflict"
                elif votes[-1] == "ok":
                    field = "delivered"
                elif votes[-1] == "drop":
                    field = "dropped"
                else:
                    field = "retry"
                decision[field] += batch[1]
            return decision
    """
    wrong = reference.replace("if version < previous:", "if version <= previous:")
    tie = {
        "delivered": ["a"],
        "dropped": [] if strict else ["c", "d"],
        "retry": ["b"],
        "conflict": ["c", "d"] if strict else [],
        "invalid": [],
        "oversize": [],
        "blocked": [],
        "rejected": [],
        "remaining": {"D": 0},
        "waiting": [],
    }
    packets = (
        (["a", "b"], ["c"], []) if history[3] == "b" else (["a", "b", "c"], [], [1])
    )
    reversed_tie = ([], [], ["a", "b", "c"]) if strict else (["a", "b"], ["c"], [])
    tests = """
        def test_s5_out_of_order():
            from app.stage5 import settle
            rows = [("b", None, "123", None), ("a", {"priority": 9}, "abc", {}),
                    ("c", None, "x", {}), ("d", None, "y", None)]
            receipts = [(2, 4, "ok"), (0, 2, "ok"), (0, 2, "ok"), (2, 4, "drop"),
                        (0, 1, "drop"), (2, 3, "retry"), (2, 4, "drop")]
            assert settle(rows, {"default": "D"}, {"D": 12}, 4, receipts) == TIE_CASE


        def test_s5_recovery_after_dispute():
            from app.stage5 import settle
            receipts = [(0, 1, "ok"), (0, 1, "drop"), (0, 3, "retry"), (0, 2, "ok"), (0, 4, "ok")]
            out = settle([("a", {}, "t", {})], {"default": "D"}, {"D": 2}, 2, receipts)
            assert out["delivered"] == ["a"]
            assert out["invalid"] == out["conflict"] == out["retry"] == out["dropped"] == []


        def test_s5_invalid_receipts():
            from app.stage5 import settle
            receipts = [(0, 1, "drop"), (0, 2, "OK"), (False, 2, "ok"), (-1, 3, "ok"),
                        (0, True, "ok"), (0, 0, "retry"), (0, 2.0, "retry"), (0, -2, "ok"),
                        (0.0, 2, "ok"), (0, 9, []), (1, 3, "ok"), ("0", 2, "retry")]
            actual = settle([("x", None, "a", {})], {"default": "D"}, {"D": 3}, 2, receipts)
            assert actual["invalid"] == list(range(1, len(receipts)))
            assert actual["dropped"] == ["x"]
            assert actual["retry"] == actual["conflict"] == actual["delivered"] == []


        def test_s5_inherited_packing():
            from app.stage5 import settle
            rows = [("c", {}, "x", None), ("a", {"priority": 1}, "y", {}),
                    ("b", {"priority": 1}, "z", {})]
            receipts = [(0, 1, "ok"), (1, 1, "drop")]
            actual = settle(rows, {"default": "D"}, {"D": 6}, 6, receipts)
            assert (actual["delivered"], actual["dropped"], actual["invalid"]) == PACKET_CASE


        def test_s5_packet_creation_order():
            from app.stage5 import settle
            rows = [("a", {}, "123", {}), ("b", {}, "123", {}), ("c", {}, "x", {}),
                    ("d", {}, "z", {}), ("e", {}, "", {})]
            acks = [(1, 1, "ok"), (0, 1, "ok"), (2, 1, "retry")]
            actual = settle(rows, {"default": "D"}, {"D": 13}, 6, acks)
            assert actual["delivered"] == ["a", "c", "b", "d"]
            assert actual["retry"] == ["e"]


        def test_s5_all_undispatched():
            from copy import deepcopy
            from app.stage5 import settle
            rows = [("a", {}, "123", None), ("c", None, "xy", {}), ("u", {}, "", 3),
                    ("q", {"priority": -1}, "", None)]
            acks = [(0, 1, "ok")]
            before = deepcopy((rows, acks))
            expected = {"remaining": {"d": 0}, "oversize": ["a"], "waiting": ["c"],
                        "blocked": [("q", "priority")], "rejected": [(2, "policy")],
                        "delivered": [], "dropped": [], "conflict": [], "retry": [], "invalid": [0]}
            assert settle(rows, {"default": "d"}, {"d": 4}, 3, acks) == expected
            assert settle(rows, {"default": "d"}, {"d": 4}, 3, acks) == expected
            assert (rows, acks) == before


        def test_s5_nonconsecutive_ties_with_retry():
            from app.stage5 import settle
            rows = [("a", {}, "a", {}), ("b", {}, "b", {}), ("c", {}, "c", {})]
            acks = [(0, 7, "drop"), (1, 3, "retry"), (2, 1, "drop"), (0, 7, "ok"),
                    (1, 3, "ok"), (0, 6, "drop"), (2, 1, "retry"), (1, 3, "ok")]
            actual = settle(rows, {"default": "D"}, {"D": 6}, 2, acks)
            assert (actual["delivered"], actual["retry"], actual["conflict"]) == REVERSED_TIE
            assert actual["invalid"] == actual["dropped"] == []
    """
    public = """
        def test_s5_public_ack():
            from app.stage5 import settle
            rows = [("m", None, "v", {})]
            acks = [(0, 2, "ok"), (0, 2, "drop"), (0, 1, "retry"), (1, 3, "ok")]
            receipt = settle(rows, {"default": "q"}, {"q": 2}, 2, acks)
            assert receipt["DECISION"] == ["m"]
            assert receipt["invalid"] == [3]


        def test_s5_public_unacknowledged():
            from app.stage5 import settle
            rows = [("m", {}, "", None), ("n", {}, "", None)]
            assert settle(rows, {"default": "d"}, {"d": 2}, 2, [])["retry"] == ["m", "n"]
    """
    return _stage(
        title,
        summary,
        contract,
        "settle(events, aliases, capacities, limit, receipts)",
        reference.replace("STRICT", str(strict)),
        alternative.replace("STRICT", str(strict)),
        wrong.replace("STRICT", str(strict)),
        tests.replace("TIE_CASE", repr(tie))
        .replace("PACKET_CASE", repr(packets))
        .replace("REVERSED_TIE", repr(reversed_tie)),
        public.replace("DECISION", "conflict" if strict else "dropped"),
    )


def _rollover(history: str) -> dict[str, str]:
    strict = history[-1] == "b"
    title = "Frozen retry envelopes" if strict else "Rolling admission windows"
    summary = (
        "Carry pending projections into the next admission window and suppress conflicting updates."
        if strict
        else "Carry pending events into the next window, allowing fresh projections to replace them in place."
    )
    rule = (
        "A pending id keeps its old projection and position. Suppress its incoming "
        "copy only if its projected (attributes, body) pair differs by Python equality. "
        "An identical incoming copy merges silently."
        if strict
        else "For a pending id, replace its attributes and body with the incoming "
        "projection in the same position. Do not suppress the replacement."
    )
    note = (
        'Keep the old body "old" and report `suppressed=["m"]`.'
        if strict
        else 'Update the body to "new" and report `suppressed=[]`.'
    )
    contract = f"""
        `app.stage6.rollover(events, aliases, capacities, limit, receipts, incoming, next_capacities)`
        uses the first five arguments as in stage 5. The incoming list has
        the same event schema with string projected bodies. Use the same aliases
        and fresh byte budgets in `next_capacities`.

        Retain old projected records in settlement `retry` order followed by
        `waiting` order. These are pending. Delivered, dropped, conflict and
        oversize ids are terminal. Other old failures have no effect on this window.

        Project incoming separately under stage 1. In its retained order,
        suppress every terminal id. {rule} Append new ids after all pending
        positions. Apply stage 3 to this combined order using projected fields,
        without applying redactions twice. Recompute priorities, routing and
        budgets. Do not pack or settle the new window.

        Return exactly `{{"admission": <complete new stage 3 result>, "suppressed":
        [ids in incoming projected order], "rejected": <stage 1 incoming rejects>}}`.
        The inner admission has no policy rejects. Preserve all inputs, and repeat
        calls independently.

        Example with `events=[("m", {{}}, "old", None)]`, `incoming=[("m", {{}}, "new", None)]`,
        `aliases={{"default": "D"}}`, both capacities `{{"D": 4}}`, limit 4 and no receipts.
        {note}
    """
    reference = """
        from app.stage1 import project
        from app.stage3 import admit
        from app.stage5 import settle


        def rollover(events, aliases, capacities, limit, receipts, incoming, next_capacities):
            state = settle(events, aliases, capacities, limit, receipts)
            old = {key: (attrs, body) for key, attrs, body in project(events)["records"]}
            pending = {key: old[key] for key in state["retry"] + state["waiting"]}
            closed = {key for kind in ("delivered", "dropped", "conflict", "oversize")
                      for key in state[kind]}
            fresh = project(incoming)
            suppressed = []
            for key, attrs, body in fresh["records"]:
                if key in closed:
                    suppressed.append(key)
                elif STRICT and key in pending:
                    if pending[key] != (attrs, body):
                        suppressed.append(key)
                else:
                    pending[key] = (attrs, body)
            rows = [(key, attrs, body, None) for key, (attrs, body) in pending.items()]
            return {"admission": admit(rows, aliases, next_capacities),
                    "suppressed": suppressed, "rejected": fresh["rejected"]}
    """
    alternative = """
        from app.stage5 import settle
        from app.stage3 import admit
        from app.stage1 import project


        def rollover(events, aliases, capacities, limit, receipts, incoming, next_capacities):
            receipt = settle(events, aliases, capacities, limit, receipts)
            all_rows = {r[0]: r for r in project(events)["records"]}
            pending = [all_rows[k] for bucket in ("retry", "waiting") for k in receipt[bucket]]
            positions = {row[0]: i for i, row in enumerate(pending)}
            retired = set().union(*(receipt[name] for name in ("oversize", "conflict", "dropped", "delivered")))
            current = project(incoming)
            blocked = []
            for row in current["records"]:
                event_id = row[0]
                if event_id in retired:
                    blocked.append(event_id)
                elif event_id not in positions:
                    pending.append(row)
                elif not STRICT:
                    pending[positions[event_id]] = row
                elif pending[positions[event_id]] != row:
                    blocked.append(event_id)
            next_window = admit([(*row, {}) for row in pending], aliases, next_capacities)
            return dict(admission=next_window, rejected=current["rejected"], suppressed=blocked)
    """
    wrong = reference.replace('state["retry"] + state["waiting"]', 'state["retry"]')
    replacement = (
        {
            "admission": {
                "admitted": [("m", "D", 0, "old")],
                "remaining": {"D": 0, "T": 5},
                "waiting": [],
                "blocked": [],
                "rejected": [],
            },
            "suppressed": ["m"],
            "rejected": [],
        }
        if strict
        else {
            "admission": {
                "admitted": [("m", "T", 4, "safe")],
                "remaining": {"D": 4, "T": 0},
                "waiting": [],
                "blocked": [],
                "rejected": [],
            },
            "suppressed": [],
            "rejected": [],
        }
    )
    equivalent = (
        ([("m", "D", 1, "x")], [], {"D": 0})
        if strict
        else ([], [("m", "priority")], {"D": 2})
    )
    dispute = (
        {
            "admitted": [],
            "remaining": {"D": 2},
            "waiting": [],
            "blocked": [],
            "rejected": [],
        }
        if history[4] == "b"
        else {
            "admitted": [("x", "D", 0, "a")],
            "remaining": {"D": 0},
            "waiting": [],
            "blocked": [],
            "rejected": [],
        }
    )
    tests = """
        def test_s6_closed_and_repaired():
            from app.stage6 import rollover
            old = [("a", {}, "A", None), ("b", {}, "B", None), ("c", {}, "large", {}),
                   ("d", {"priority": -1}, "d", {}), ("e", {}, "e", 0)]
            fresh = [(key, {}, "x", {}) for key in "cdbae"]
            result = rollover(old, {"default": "D"}, {"D": 10}, 2, [(0, 1, "ok"), (1, 1, "drop")],
                              fresh, {"D": 4})
            assert result == {"admission": {"admitted": [("d", "D", 0, "x"), ("e", "D", 0, "x")],
                                            "waiting": [], "blocked": [], "rejected": [], "remaining": {"D": 0}},
                              "suppressed": ["c", "b", "a"], "rejected": []}


        def test_s6_projection_updates():
            from copy import deepcopy
            from app.stage6 import rollover
            old = [("m", {}, "old", None)]
            ops = {"attributes": [{"priority": 4, "route": "t"}, ["tag"]], "log_body": ["safe", []]}
            fresh = [("m", None, "hidden", ops)]
            args = (old, {"default": "D", "t": "T"}, {"D": 4}, 4, [], fresh, {"D": 4, "T": 5})
            snapshot = deepcopy(args)
            expected = REPLACEMENT
            assert rollover(*args) == expected
            assert rollover(*args) == expected
            assert args == snapshot


        def test_s6_delivery_order_then_waiting():
            from app.stage6 import rollover
            rows = [("a", {}, "123", {}), ("b", {}, "123", {}), ("c", {}, "x", {}),
                    ("d", {}, "z", {}), ("e", {}, "", {})]
            actual = rollover(rows, {"default": "D"}, {"D": 12}, 6, [], [("f", {}, "", None)], {"D": 13})
            assert [r[0] for r in actual["admission"]["admitted"]] == ["a", "c", "b", "d", "e"]
            assert actual["admission"]["waiting"] == ["f"]
            assert actual["admission"]["remaining"] == {"D": 0}


        def test_s6_disputed_retry():
            from app.stage6 import rollover
            rows = [("x", None, "a", {})]
            result = rollover(rows, {"default": "D"}, {"D": 2}, 2,
                              [(0, 2, "ok"), (0, 2, "retry")], [], {"D": 2})
            assert result == {"admission": DISPUTE, "rejected": [], "suppressed": []}


        def test_s6_merge_same_projection():
            from app.stage6 import rollover
            old = [("x", None, "private", {"log_body": ["ok", []]}), ("y", None, "Y", {})]
            fresh = [("y", {}, "bad", []), ("x", {}, "ok", None), ("x", {}, "ok", None)]
            result = rollover(old, {"default": "d"}, {"d": 0}, 4, [], fresh, {"d": 5})
            assert result == {"admission": {"admitted": [("x", "d", 0, "ok"), ("y", "d", 0, "Y")],
                                            "waiting": [], "blocked": [], "rejected": [], "remaining": {"d": 0}},
                              "suppressed": [], "rejected": [(0, "policy"), (2, "repeat")]}


        def test_s6_reprioritize():
            from app.stage6 import rollover
            rows = [("m", None, "x", None)]
            fresh = [("g", {"priority": 7}, "é", {}), ("u", {"route": "other"}, "", None)]
            actual = rollover(rows, {"default": "Q"}, {"Q": 2}, 2, [], fresh, {"Q": 3})
            assert actual == {"admission": {"admitted": [("g", "Q", 7, "é")], "waiting": ["m"],
                                            "blocked": [("u", "route")], "rejected": [], "remaining": {"Q": 0}},
                              "suppressed": [], "rejected": []}


        def test_s6_empty_window():
            from app.stage6 import rollover
            assert rollover([], {}, {}, 2, [(0, 1, "ok")], [], {"D": 9}) == {
                "admission": {"admitted": [], "waiting": [], "remaining": {"D": 9}, "blocked": [], "rejected": []},
                "suppressed": [], "rejected": []}


        def test_s6_equal_projections_different_priority_types():
            from app.stage6 import rollover
            old = [("m", {"priority": 1}, "x", None)]
            fresh = [("m", {"priority": True}, "x", None)]
            # Python equality treats 1 and True as equal. Only 1 is a valid priority.
            result = rollover(old, {"default": "D"}, {"D": 2}, 2, [], fresh, {"D": 2})
            admission = result["admission"]
            assert (admission["admitted"], admission["blocked"], admission["remaining"]) == EQUIVALENT
            assert admission["waiting"] == admission["rejected"] == []
            assert result["suppressed"] == result["rejected"] == []
    """
    public = """
        def test_s6_public_rollover():
            from app.stage6 import rollover
            old, fresh = [("m", {}, "old", None)], [("m", {}, "new", None)]
            result = rollover(old, {"default": "D"}, {"D": 4}, 4, [], fresh, {"D": 4})
            assert result["admission"]["admitted"] == [("m", "D", 0, "BODY")]
            assert result["suppressed"] == SUPPRESSED


        def test_s6_public_unspent():
            from app.stage6 import rollover
            old = [("a", {}, "x", None), ("b", {}, "y", {})]
            result = rollover(old, {"default": "D"}, {"D": 2}, 2,
                              [(0, 1, "ok")], [("a", {}, "x", {})], {"D": 2})
            assert result["suppressed"] == ["a"]
            assert result["admission"]["admitted"] == [("b", "D", 0, "y")]
    """
    return _stage(
        title,
        summary,
        contract,
        "rollover(events, aliases, capacities, limit, receipts, incoming, next_capacities)",
        reference.replace("STRICT", str(strict)),
        alternative.replace("STRICT", str(strict)),
        wrong.replace("STRICT", str(strict)),
        tests.replace("REPLACEMENT", repr(replacement))
        .replace("DISPUTE", repr(dispute))
        .replace("EQUIVALENT", repr(equivalent)),
        public.replace("BODY", "old" if strict else "new").replace(
            "SUPPRESSED", repr(["m"] if strict else [])
        ),
    )
