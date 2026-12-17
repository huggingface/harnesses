"""Local Track 2 author for increasingly demanding snapshot recovery workflows.

Each node contributes one more application module, a discoverable contract and
behavioral checks. Ancestors remain part of the task for either sibling.
"""

from __future__ import annotations

from textwrap import dedent


def _block(text: str) -> str:
    return dedent(text).strip() + "\n"


def _stage(
    depth: int,
    title: str,
    summary: str,
    signature: str,
    contract: str,
    reference: str,
    alternative: str,
    wrong: str,
    cases: list[tuple[str, tuple, object]],
    smoke: tuple[tuple, object],
) -> dict[str, str]:
    name = signature.split("(")[0]

    def check(label, args, expected):
        body = ", ".join(map(repr, args))
        return (
            f"def test_s{depth}_{label}():\n"
            f"    from app import stage{depth}\n"
            f"    assert stage{depth}.{name}({body}) == {expected!r}\n"
        )

    immutable = (
        f"def test_s{depth}_replay():\n"
        f"    from app import stage{depth}\n"
        "    from copy import deepcopy\n"
        f"    args = {cases[-1][1]!r}\n"
        "    original = deepcopy(args)\n"
        "    for _ in range(2):\n"
        f"        assert stage{depth}.{name}(*args) == {cases[-1][2]!r}\n"
        "        assert args == original\n"
    )
    return {
        "title": title,
        "summary": summary,
        "contract": (
            f"# {title}\n\nImplement `app.stage{depth}.{signature}`. "
            "Do not modify inputs. Repeated calls must give the same result.\n\n"
            + _block(contract)
        ),
        "stub": (
            f"def {signature}:\n"
            f'    """{summary} See context/stage_{depth}.md."""\n'
            "    raise NotImplementedError\n"
        ),
        "reference": _block(reference),
        "alternative": _block(alternative),
        "wrong": _block(wrong),
        "tests": "\n\n".join([check(*case) for case in cases] + [immutable]),
        "public": check("example", *smoke),
    }


def _first(branch: str) -> dict[str, str]:
    first = branch == "a"
    # The two readers use different ways of detecting a confirmation.
    winner = "True" if first else "vote == previous"
    reference = f"""
        from app import preview

        def reconcile(attempts):
            result = []
            for ticket, old, updates, probes in attempts:
                previous = None
                reads = 0
                state = "unknown"
                for fresh, available in probes:
                    report = preview(old, fresh, updates, available)
                    reads += report["refreshes"]
                    vote = report["outcome"]
                    if isinstance(vote, bool) and ({winner}):
                        state = "landed" if vote else "missing"
                        break
                    previous = vote if isinstance(vote, bool) else None
                result.append((ticket, state, reads))
            return result
    """
    quorum = 1 if first else 2
    alternative = f"""
        from app import preview

        def classify(old, updates, probes):
            run = []
            for index, (fresh, online) in enumerate(probes, 1):
                value = preview(old, fresh, updates, online)["outcome"]
                if type(value) is not bool:
                    run.clear()
                    continue
                if run and value != run[-1]:
                    run.clear()
                run.append(value)
                if len(run) == {quorum}:
                    return ("missing", "landed")[value], index
            return "unknown", len(probes)

        def reconcile(attempts):
            return [(ticket, *classify(old, changes, reads))
                    for ticket, old, changes, reads in attempts]
    """
    wrong = reference.replace(
        "if isinstance(vote, bool) and (" + winner + "):",
        "if isinstance(vote, bool) and (True):"
        if not first
        else "if vote is not None:",
    )
    rule = (
        "Use the first boolean outcome. Skip failed refreshes."
        if first
        else "Require two adjacent matching boolean outcomes. A failed refresh "
        "breaks the streak and an opposite boolean starts a new streak. "
        "Compare outcomes, even if the two snapshot lists differ."
    )
    add = [["add", 0], ["other", 8], ["add", 0]]
    hit, miss, down = [[0], True], [[8], True], [[0], False]
    smoke = ([["A", [], [["add", 7]], [[[], False], [[7], True], [[7], True]]]],)
    example = [("A", "landed", 1 + quorum)]
    cases = [
        ("empty", ([],), []),
        ("absent", ([["T", [0], add, []]],), [("T", "unknown", 0)]),
        ("offline", ([["T", [0], add, [down, down]]],), [("T", "unknown", 2)]),
        (
            "non_add",
            ([["x", [0], add, [miss, miss, hit]]],),
            [("x", "missing", quorum)],
        ),
        ("no_updates", ([["x", [0], [], [hit, hit]]],), [("x", "missing", quorum)]),
        (
            "streak",
            ([["u", [], add, [hit, down, hit]]],),
            [("u", "landed", 1)] if first else [("u", "unknown", 3)],
        ),
        (
            "change",
            ([["c", [], add, [miss, hit, [[0, 5], True], down]]],),
            [("c", "missing", 1)] if first else [("c", "landed", 3)],
        ),
        (
            "independent",
            (
                [
                    ["z", [], add, [down, hit, hit, miss]],
                    ["x", [], [["add", 5], ["add", 8]], [miss, miss]],
                    ["z", [0], add, [miss, down, miss, miss]],
                ],
            ),
            [
                ("z", "landed", 1 + quorum),
                ("x", "landed", quorum),
                ("z", "missing", 1 if first else 4),
            ],
        ),
    ]
    return _stage(
        1,
        "Retry failed catalog refreshes"
        if first
        else "Confirm consecutive catalog reads",
        "Classify each commit using ordered catalog probes and count refreshes.",
        "reconcile(attempts)",
        f"""
        Each item of the ordered list `attempts` is `[ticket, old, updates, probes]`.
        The ticket is a string and may repeat. Each probe is `[fresh, available]`.
        All other fields follow the original preview contract, with lists for old and fresh.
        For each attempt independently, consider `preview(old, fresh, updates, available)`
        in probe order. {rule}

        Stop when the rule is met. True means `landed`, False means `missing`.
        If no decision is reached, use `unknown`, including for an empty probe list.
        Return one tuple `(ticket, state, reads)` per attempt in input order. Count
        every refresh through the decision, including failures. Return [] for no attempts.

        Example: `reconcile({smoke[0]!r})` returns `{example!r}`.
        """,
        reference,
        alternative,
        wrong,
        cases,
        (smoke, example),
    )


def _attempts(history: str, specs: str) -> list[list]:
    """Prepare raw observations for an offline fixture, including prior read rules.

    Compact notation in the author only: x+2, y-3 and z?1 stand for landed
    after two reads, missing after three, and unknown after one, respectively.
    """
    votes = 1 if history[0] == "a" else 2
    result = []
    for spec in specs.split():
        name, state, count = spec[:-2], spec[-2], int(spec[-1])
        assert name and state in "+-?"
        good = 0 if state == "?" else votes
        assert count >= good
        probes = [[[], False] for _ in range(count - good)]
        probes.extend([([0] if state == "+" else []), True] for _ in range(good))
        result.append([name, [], [["add", 0]], probes])
    return result


def _second(history: str) -> dict[str, str]:
    strict = history[1] == "b"
    condition = '"landed" in seen'
    if strict:
        condition += ' and "missing" not in seen'
    reference = f"""
        from app.stage1 import reconcile

        def coalesce(attempts):
            evidence, reads = {{}}, {{}}
            for ticket, state, count in reconcile(attempts):
                evidence.setdefault(ticket, set()).add(state)
                reads[ticket] = reads.get(ticket, 0) + count
            result = []
            for ticket, seen in evidence.items():
                action = "review"
                if {condition}:
                    action = "close"
                elif seen == {{"missing"}}:
                    action = "retry"
                result.append((ticket, action, reads[ticket]))
            return result
    """
    close = "landed and not missing" if strict else "landed"
    alternative = f"""
        from app.stage1 import reconcile

        def coalesce(attempts):
            groups = {{}}
            for ticket, value, reads in reconcile(attempts):
                groups.setdefault(ticket, []).append((value, reads))
            output = []
            for name, records in groups.items():
                states, costs = zip(*records)
                landed = states.count("landed")
                missing = states.count("missing")
                if missing == len(records):
                    decision = "retry"
                elif {close}:
                    decision = "close"
                else:
                    decision = "review"
                output.append((name, decision, sum(costs)))
            return output
    """
    wrong = reference.replace(
        condition, '"landed" in seen' if strict else 'seen == {"landed"}'
    )
    rule = (
        "Close only if at least one attempt landed and none is missing. "
        "A landed/missing conflict always needs review."
        if strict
        else "Close as soon as there is evidence that any attempt landed, even with "
        "missing or unknown results. Still count all reads."
    )
    conflict = "review" if strict else "close"
    example = _attempts(history, "r+2 r-2")
    answer = [("r", conflict, 4)]
    cases = [
        ("empty", ([],), []),
        ("unread", (_attempts(history, "z?0"),), [("z", "review", 0)]),
        ("mixed", (_attempts(history, "g?1 g-2"),), [("g", "review", 3)]),
        ("proof", (_attempts(history, "x?1 x+2 x?0"),), [("x", "close", 3)]),
        ("all_absent", (_attempts(history, "A-3 A-2"),), [("A", "retry", 5)]),
        (
            "single_probe",
            ([["Q", [], [["add", 0]], [[[0], True]]]],),
            [("Q", "close" if history[0] == "a" else "review", 1)],
        ),
        (
            "interleaved",
            (_attempts(history, "z-2 A?1 red-2 z+3 red-2 A+2 z?1"),),
            [("z", conflict, 6), ("A", "close", 3), ("red", "retry", 4)],
        ),
    ]
    return _stage(
        2,
        "Escalate conflicting commit evidence"
        if strict
        else "Merge commit evidence by ticket",
        "Combine all attempts for each ticket into a recovery decision and read total.",
        "coalesce(attempts)",
        f"""
        Use the stage 1 input format and reconcile each attempt. Return a list
        of `(ticket, action, reads)` tuples, one per distinct ticket in first
        appearance order. Include nonadjacent repeats. Sum every attempt's reads
        for the ticket, including unsuccessful refreshes.

        {rule} Use `close` for close. Use `retry` if every attempt is missing.
        Use `review` for all remaining tickets. The empty list gives [].

        Example: `coalesce({example!r})` returns `{answer!r}`.
        """,
        reference,
        alternative,
        wrong,
        cases,
        ((example,), answer),
    )


def _third(history: str) -> dict[str, str]:
    strict = history[2] == "b"
    expand = "check.extend(requires.get(key, []))" if strict else ""
    reference = f"""
        from app.stage2 import coalesce

        def worklist(attempts, requires):
            rows = coalesce(attempts)
            closed = {{ticket for ticket, action, _ in rows if action == "close"}}
            result = []
            for ticket, action, reads in rows:
                if action == "close":
                    continue
                check = list(requires.get(ticket, []))
                visited = set()
                while check:
                    key = check.pop()
                    if key not in closed:
                        result.append((ticket, "hold", 0))
                        break
                    if key in visited:
                        continue
                    visited.add(key)
                    {expand}
                else:
                    cost = reads + (2 if action == "review" else 1)
                    result.append((ticket, action, cost))
            return result
    """
    closure = (
        """
        while True:
            valid = {x for x in trusted if trusted.issuperset(requires.get(x, []))}
            if valid == trusted:
                break
            trusted = valid
        """
        if strict
        else ""
    )
    alternative = """
        from app.stage2 import coalesce

        def worklist(attempts, requires):
            current = coalesce(attempts)
            trusted = {k for k, status, count in current if status == "close"}
            CLOSURE
            rows = []
            for key, mode, count in current:
                if mode != "close":
                    if trusted.issuperset(requires.get(key, [])):
                        rows.append((key, mode, count + {"retry": 1, "review": 2}[mode]))
                    else:
                        rows.append((key, "hold", 0))
            return rows
    """
    alternative = _block(alternative).replace(
        "CLOSURE", _block(closure).rstrip().replace("\n", "\n    ")
    )
    wrong = (
        reference.replace(expand, "")
        if strict
        else reference.replace(
            "if key not in closed:",
            "if key not in closed and key in {r[0] for r in rows}:",
        )
    )
    rule = (
        "Check every reachable prerequisite, including those of closed tickets. "
        "Repeated paths and cycles entirely among closed tickets are harmless. "
        "A path back to the open ticket blocks it."
        if strict
        else "Check direct prerequisites only. A closed ticket satisfies a direct "
        "requirement even when its own prerequisites are missing."
    )
    example = _attempts(history, "x-2 A+2")
    graph = {"x": ["A"], "A": ["lost"]}
    answer = [("x", "hold", 0)] if strict else [("x", "retry", 3)]
    cases = [
        ("empty", ([], {"absent": ["zero"]}), []),
        ("unseen", (_attempts(history, "w?1"), {"w": ["lost"]}), [("w", "hold", 0)]),
        ("self", (_attempts(history, "x?0"), {"x": ["x"]}), [("x", "hold", 0)]),
        (
            "missing_before_closed",
            (_attempts(history, "r-2 c+2"), {"r": ["lost", "c"]}),
            [("r", "hold", 0)],
        ),
        (
            "cycle",
            (
                _attempts(history, "t-3 B+2 A+2"),
                {"t": ["A", "B", "B"], "A": ["B"], "B": ["A"]},
            ),
            [("t", "retry", 4)],
        ),
        (
            "chain",
            (_attempts(history, "z?0 p+2 m+2"), {"z": ["p"], "p": ["m"], "m": ["z"]}),
            [("z", "hold", 0)] if strict else [("z", "review", 2)],
        ),
        (
            "conflict",
            (_attempts(history, "t-2 k+2 k-2"), {"t": ["k"]}),
            [("t", "retry", 3)]
            if history[1] == "a"
            else [("t", "hold", 0), ("k", "review", 6)],
        ),
        (
            "costs",
            (_attempts(history, "x-2 A+2 y?1 w-2 x-3"), {"w": ["A", "y"], "x": ["A"]}),
            [("x", "retry", 6), ("y", "review", 3), ("w", "hold", 0)],
        ),
    ]
    return _stage(
        3,
        "Validate snapshot dependency chains"
        if strict
        else "Price outstanding catalog repairs",
        "Hold blocked tickets and price the remaining recovery work.",
        "worklist(attempts, requires)",
        f"""
        Use the stage 2 decisions in order. Skip closed tickets. `requires` maps
        ticket names to lists of prerequisite ticket names. Unlisted keys have no
        prerequisites. {rule}

        A ticket is blocked if any required ticket is absent from the decisions
        or has an action other than `close`. Duplicate requirements have no extra
        effect. Return a list of tuples in stage 2 order. Emit `(ticket, "hold", 0)`
        for blocked tickets. Otherwise emit `(ticket, action, units)`, preserving
        the stage 2 action. Units are total reads plus 2 for review or 1 for retry.

        Example: `worklist({example!r}, {graph!r})` returns `{answer!r}`.
        """,
        reference,
        alternative,
        wrong,
        cases,
        ((example, graph), answer),
    )


def _fourth(history: str) -> dict[str, str]:
    strict = history[3] == "b"
    passes = 1 if strict else 2
    reference = f"""
        from app.stage3 import worklist

        def schedule(attempts, requires, lanes, budget):
            work = worklist(attempts, requires)
            held = [ticket for ticket, action, _ in work if action == "hold"]
            waiting = [row for row in work if row[1] != "hold"]
            priority = sorted(waiting, key=lambda row: row[1] != "review")
            send, assigned, used = [], set(), set()
            for sweep in range({passes}):
                for ticket, action, units in priority:
                    lane = lanes.get(ticket, ticket)
                    if ticket in assigned or units > budget or (sweep == 0 and lane in used):
                        continue
                    send.append((ticket, units))
                    assigned.add(ticket)
                    used.add(lane)
                    budget -= units
            return {{"send": send, "defer": [t for t, _, _ in waiting if t not in assigned],
                    "hold": held, "left": budget}}
    """
    alternative = f"""
        from app.stage3 import worklist

        def schedule(attempts, requires, lanes, budget):
            rows = worklist(attempts, requires)
            held = [key for key, mode, _ in rows if mode == "hold"]
            open_work = {{k: (action, cost) for k, action, cost in rows if action != "hold"}}
            chosen = []
            while open_work:
                occupied = {{lanes.get(k, k) for k, _ in chosen}}
                feasible = [k for mode in ("review", "retry")
                            for k, (action, cost) in open_work.items()
                            if action == mode and cost <= budget]
                fresh = [k for k in feasible if lanes.get(k, k) not in occupied]
                eligible = {"fresh" if strict else "fresh or feasible"}
                if not eligible:
                    break
                key = eligible[0]
                _, cost = open_work.pop(key)
                chosen.append((key, cost))
                budget -= cost
            return dict(send=chosen, defer=list(open_work), hold=held, left=budget)
    """
    wrong = reference.replace(f"range({passes})", f"range({3 - passes})")
    rule = (
        "Stop after this pass. A lane is limited to one send for the entire call."
        if strict
        else "Then make one more pass through the same priority order over unsent "
        "tickets. Ignore lane usage on this pass. Keep the remaining budget."
    )

    def result(send, defer, hold, left):
        return {"send": send, "defer": defer, "hold": hold, "left": left}

    def args(specs, budget, lanes=None, requires=None):
        return _attempts(history, specs), requires or {}, lanes or {}, budget

    example = args("t?0 u-2", 5, {"t": "desk", "u": "desk"})
    answer = (
        result([("t", 2)], ["u"], [], 3)
        if strict
        else result([("t", 2), ("u", 3)], [], [], 0)
    )
    cases = [
        ("empty", args("", 7), result([], [], [], 7)),
        (
            "zero",
            args("ok+2 d?1 h?0", 0, requires={"d": ["ok"], "h": ["q"]}),
            result([], ["d"], ["h"], 0),
        ),
        ("urgent", args("x-2 y?1 z-2", 3), result([("y", 3)], ["x", "z"], [], 0)),
        (
            "defer_in_worklist_order",
            args("x-2 y?0 z?1", 0),
            result([], ["x", "y", "z"], [], 0),
        ),
        (
            "unaffordable",
            args("b?3 c?0 a-2", 3, {"b": "c"}),
            result([("c", 2)], ["b", "a"], [], 1),
        ),
        (
            "lanes",
            args("m?0 n?0 b-2 a-2", 8, {"n": "m", "a": "b"}),
            result([("m", 2), ("b", 3)], ["n", "a"], [], 3)
            if strict
            else result([("m", 2), ("b", 3), ("n", 2)], ["a"], [], 1),
        ),
        (
            "indirect",
            args(
                "open-2 old+2 h?1",
                6,
                requires={"open": ["old"], "old": ["absent"], "h": ["open"]},
            ),
            result([], [], ["open", "h"], 6)
            if history[2] == "b"
            else result([("open", 3)], [], ["h"], 3),
        ),
        (
            "backfill",
            args(
                "x-2 y?1 z?0 c+2 h?1 y?1",
                9,
                {"y": "a", "z": "a"},
                {"x": ["c"], "h": ["absent"]},
            ),
            result([("y", 4), ("x", 3)], ["z"], ["h"], 2)
            if strict
            else result([("y", 4), ("x", 3), ("z", 2)], [], ["h"], 0),
        ),
    ]
    return _stage(
        4,
        "Limit each repair lane to one dispatch"
        if strict
        else "Backfill spare recovery capacity",
        "Dispatch catalog work by urgency, lane and available units.",
        "schedule(attempts, requires, lanes, budget)",
        f"""
        Start with the stage 3 worklist. Budget is a nonnegative integer.
        The string lane of a ticket is `lanes.get(ticket, ticket)`; an explicit
        lane and a default with the same name share capacity. Set holds aside.
        Process all reviews first, then retries, preserving order within each group.
        Send a ticket only if its full cost fits the remaining budget and its lane
        is unused. Spend the cost and mark its lane used on send only.
        {rule}

        Return a dict with `send` (list of (ticket, units) tuples in dispatch order),
        `defer` (unsent reviews and retries by ticket), `hold` (held tickets),
        and `left` (unspent units). Both lists of ticket names use original worklist order.

        Example: `schedule({", ".join(map(repr, example))})` returns `{answer!r}`.
        """,
        reference,
        alternative,
        wrong,
        cases,
        (example, answer),
    )


def _fifth(history: str) -> dict[str, str]:
    capped = history[4] == "b"
    expiry = """
                if i + 1 < len(budgets):
                    excess = max(0, credit - budgets[i + 1])
                    expired += excess
                    credit -= excess"""
    template = """
        from app.stage4 import schedule

        def waves(attempts, requires, lanes, budgets):
            active = attempts
            windows = []
            credit = expired = 0
            plan = schedule(active, requires, lanes, 0)
            for i, grant in enumerate(budgets):
                plan = schedule(active, requires, lanes, credit + grant)
                windows.append(plan["send"])
                issued = {key for key, units in plan["send"]}
                active = [attempt for attempt in active if attempt[0] not in issued]
                credit = plan["left"]{expiry}
            return dict(waves=windows, pending=plan["defer"], held=plan["hold"],
                        balance=credit, expired=expired)
    """
    alternative = f"""
        from app.stage4 import schedule

        def waves(attempts, requires, lanes, budgets):
            sent = set()
            waves = []
            balance = 0
            for amount in budgets:
                remaining = [row for row in attempts if row[0] not in sent]
                carry = {"min(balance, amount)" if capped else "balance"}
                batch = schedule(remaining, requires, lanes, amount + carry)
                waves.append(batch["send"])
                sent.update(name for name, cost in batch["send"])
                balance = batch["left"]
            outstanding = schedule([row for row in attempts if row[0] not in sent],
                                   requires, lanes, 0)
            spent = sum(cost for batch in waves for _, cost in batch)
            return {{"waves": waves, "pending": outstanding["defer"], "held": outstanding["hold"],
                    "balance": balance, "expired": sum(budgets) - spent - balance}}
    """
    reference = template.replace("{expiry}", expiry if capped else "")
    wrong = template.replace("{expiry}", "" if capped else expiry)
    rule = (
        "Before each window after the first, cap the credit carried into that "
        "window at its grant. The excess expires permanently. Do this before "
        "adding the grant, including for a zero grant. Nothing expires after the last window."
        if capped
        else "Carry all unused credit forward. No units expire."
    )

    def args(specs, budgets, requires=None, lanes=None):
        return _attempts(history, specs), requires or {}, lanes or {}, budgets

    def result(waves, pending, held, balance, expired):
        return {
            "waves": waves,
            "pending": pending,
            "held": held,
            "balance": balance,
            "expired": expired,
        }

    example = args("d-3", [3, 1])
    answer = (
        result([[], []], ["d"], [], 2, 2)
        if capped
        else result([[], [("d", 4)]], [], [], 0, 0)
    )
    cases = [
        (
            "no_grants",
            args("h?1 x-2 c+2", [], {"h": ["x"]}),
            result([], ["x"], ["h"], 0, 0),
        ),
        ("unfunded", args("n?0", [0, 0]), result([[], []], ["n"], [], 0, 0)),
        (
            "closed",
            args("A+2", [5, 1, 3]),
            result([[], [], []], [], [], 5 if capped else 9, 4 if capped else 0),
        ),
        (
            "lane_reset",
            args("c-2 u-2", [6, 3], lanes={"c": "u"}),
            result(
                [[("c", 3)], [("u", 3)]]
                if history[3] == "b"
                else [[("c", 3), ("u", 3)], []],
                [],
                [],
                3,
                0,
            ),
        ),
        (
            "gap",
            args("a-2", [2, 0, 1]),
            result([[], [], []], ["a"], [], 1, 2)
            if capped
            else result([[], [], [("a", 3)]], [], [], 0, 0),
        ),
        (
            "duplicates",
            args("X?0 X?0 Y-2", [2, 3]),
            result([[("X", 2)], [("Y", 3)]], [], [], 0, 0),
        ),
        (
            "mixed",
            args("t-2 a?1 c+2 h?0 a?0", [3, 2, 1], {"t": ["c"], "h": ["a"]}),
            result([[("a", 3)], [], []], ["t"], ["h"], 2, 1)
            if capped
            else result([[("a", 3)], [], [("t", 3)]], [], ["h"], 0, 0),
        ),
    ]
    stage = _stage(
        5,
        "Expire excess carry between repair windows"
        if capped
        else "Plan multiple recovery windows",
        "Roll repair credits forward while keeping each dispatch unique.",
        "waves(attempts, requires, lanes, budgets)",
        f"""
        Each nonnegative integer in `budgets` grants units for one window.
        Start with zero credit. {rule} Add each grant and apply stage 4 to
        the remaining attempts and resulting credit. Reset lane usage in each
        window. Remove every attempt of sent tickets before the next window.
        Keep closed tickets as evidence. Dispatch alone never closes a ticket.
        Leave requires and lanes unchanged.

        Return `waves` (list of stage 4 send lists, even empty ones), `pending`
        and `held` (final defer and hold lists), `balance` (final unused credit)
        and `expired` (total expired units) in a dict. Without windows, waves is
        empty and the outstanding lists come from stage 4 at budget zero.

        Example: `waves({", ".join(map(repr, example))})` returns `{answer!r}`.
        """,
        reference,
        alternative,
        wrong,
        cases,
        (example, answer),
    )

    if history == "aabab":
        stage["contract"] += "\n" + _block("""
            Use the exact lowercase states and actions from stages 1 to 4.
            The first successful read decides each attempt, even after failures.
            A match on any added snapshot ID (including 0) means `landed` and
            the ticket gets `close`. Without a match that read means `missing`.
            Only tickets with all attempts missing get `retry`. A ticket with
            one attempt and only failed reads is `unknown` at stage 1 and
            `review` at stage 2. If its prerequisites are all closed, including
            indirect ones, zero budget puts it in `defer`. Only a missing or
            unclosed prerequisite causes `hold`.

            In each window scan reviews then retries, in worklist order within
            each group. Finish the first pass with one send per lane at most.
            Scan unsent tickets in that same priority order again, ignoring lanes
            and sending each ticket whose full cost still fits. Keep sends in dispatch order.
            Keep `pending` and `held` in original worklist order.

            A probe is one read within an attempt. Only the entire attempt can
            have state `unknown`, and only if every read fails or there are no
            probes. For example, with updates `[["add", 9]]`, probes
            `[[[], False], [[], True]]` give one `missing` attempt with two
            reads. The available empty snapshot proves the ID is absent.
            Any number of such attempts on the same ticket gives `retry`.
            If another attempt has no available read, the mixture of
            `missing` and `unknown` gives `review` in the absence of a match.
        """)
        for label, grants, sends in (
            ("lane_order", [6, 3], [[("c", 3), ("z", 3)], [("u", 3)]]),
            ("lane_backfill", [9, 0], [[("c", 3), ("z", 3), ("u", 3)], []]),
        ):
            inputs = args(
                "p+2 h?0 c-2 u-2 z-2", grants,
                requires={"h": ["absent"], "z": ["p"]}, lanes={"c": "u"},
            )
            expected = result(sends, [], ["h"], 0, 0)
            body = ", ".join(map(repr, inputs))
            stage["tests"] += (
                f"\n\ndef test_s5_{label}():\n"
                "    from app import stage5\n"
                f"    assert stage5.waves({body}) == {expected!r}\n"
            )
    return stage


def _sixth(history: str) -> dict[str, str]:
    strict = history[5] == "b"
    quorum = 2 if strict else 1
    reference = f"""
        from app.stage5 import waves

        def settle(attempts, requires, lanes, budgets, events):
            plan = waves(attempts, requires, lanes, budgets)
            issued = {{key: (number, cost) for number, batch in enumerate(plan["waves"], 1)
                      for key, cost in batch}}
            rejected = 0
            workers = set()
            votes = {{}}
            final = {{}}
            for wave, ticket, worker, kind in events:
                if (ticket not in issued or issued[ticket][0] != wave or
                    kind not in ("done", "cancel") or not worker or
                    (ticket, worker) in workers or ticket in final):
                    rejected += 1
                    continue
                workers.add((ticket, worker))
                pair = ticket, kind
                votes[pair] = votes.get(pair, 0) + 1
                if votes[pair] == {quorum}:
                    final[ticket] = kind
            out = dict(done=[], cancel=[], open=[], spent=0, reserved=0,
                       credit=plan["balance"], expired=plan["expired"], rejected=rejected)
            for ticket, (_, cost) in issued.items():
                state = final.get(ticket, "open")
                out[state].append(ticket)
                out[{{"done":"spent", "cancel":"credit", "open":"reserved"}}[state]] += cost
            return out
    """
    alternative = f"""
        from collections import Counter
        from app.stage5 import waves

        def settle(attempts, requires, lanes, budgets, events):
            plan = waves(attempts, requires, lanes, budgets)
            buckets = {{"done": [], "cancel": [], "open": []}}
            totals = Counter()
            ignored = len(events)
            for index, batch in enumerate(plan["waves"], 1):
                for name, price in batch:
                    replies = {{}}
                    state = "open"
                    for window, key, actor, vote in events:
                        if (window, key) != (index, name):
                            continue
                        if actor and actor not in replies and vote in ("done", "cancel"):
                            replies[actor] = vote
                            ignored -= 1
                            if list(replies.values()).count(vote) >= {quorum}:
                                state = vote
                                break
                    buckets[state].append(name)
                    totals[state] += price
            return dict(**buckets, spent=totals["done"], reserved=totals["open"],
                        credit=plan["balance"] + totals["cancel"],
                        expired=plan["expired"], rejected=ignored)
    """
    wrong = reference.replace(
        f"votes[pair] == {quorum}", f"votes[pair] == {3 - quorum}"
    )
    rule = (
        "A decision is final when two distinct workers agree on a kind for the "
        "ticket. Opposing votes do not reset a count. The first kind to reach "
        "two wins. Fewer votes leave the ticket open."
        if strict
        else "The first accepted vote for a ticket is final. Without a vote the ticket stays open."
    )

    def args(specs, budgets, events, requires=None, lanes=None):
        return _attempts(history, specs), requires or {}, lanes or {}, budgets, events

    def result(done, cancel, unresolved, spent, reserved, credit, rejected, expired=0):
        return {
            "done": done,
            "cancel": cancel,
            "open": unresolved,
            "spent": spent,
            "reserved": reserved,
            "credit": credit,
            "rejected": rejected,
            "expired": expired,
        }

    dispatched = [1, "d", "worker", "done"]
    example = args("d?0", [3], [dispatched])
    answer = (
        result([], [], ["d"], 0, 2, 1, 0)
        if strict
        else result(["d"], [], [], 2, 0, 1, 0)
    )
    lane_events = [
        [1, "u", "a", "done"],
        [1, "u", "b", "done"],
        [2, "u", "a", "cancel"],
        [2, "u", "b", "cancel"],
    ]
    lane_result = (
        result([], ["u"], ["t"], 0, 3, 6, 4 - quorum)
        if history[3] == "b"
        else result(["u"], [], ["t"], 3, 3, 3, 4 - quorum)
    )
    cases = [
        ("empty", args("", [], [dispatched]), result([], [], [], 0, 0, 0, 1)),
        (
            "unreported",
            args("d?0 r-2 w?1", [2], [], {"w": ["d"]}),
            result([], [], ["d"], 0, 2, 0, 0),
        ),
        (
            "stale",
            args(
                "d?0",
                [2],
                [
                    [0, "d", "worker", "done"],
                    [1, "", "x", "done"],
                    [1, "d", "", "done"],
                    [1, "d", "worker", "pending"],
                    dispatched,
                    dispatched,
                    [1, "d", "x", "done"],
                ],
            ),
            result(["d"], [], [], 2, 0, 0, 7 - quorum),
        ),
        (
            "vote_once",
            args("d?0", [3], [dispatched, [1, "d", "worker", "cancel"]]),
            result([], [], ["d"], 0, 2, 1, 1)
            if strict
            else result(["d"], [], [], 2, 0, 1, 1),
        ),
        (
            "lane_dispatch",
            args("t-2 u-2", [6, 3], lane_events, lanes={"u": "t"}),
            lane_result,
        ),
        (
            "expired_window",
            args("x-3", [3, 1], [[2, "x", "a", "done"], [2, "x", "b", "done"]]),
            result([], [], [], 0, 0, 2, 2, 2)
            if history[4] == "b"
            else result(["x"], [], [], 4, 0, 0, 2 - quorum),
        ),
        (
            "arrival_order",
            args(
                "x-2 z?1 b?0",
                [8],
                [[1, k, w, "done"] for k in ("x", "b", "z") for w in ("u", "v")],
            ),
            result(["z", "b", "x"], [], [], 8, 0, 0, 6 - 3 * quorum),
        ),
        (
            "competing",
            args(
                "t?0 b?0 z?1",
                [7],
                [
                    [1, "b", "a", "cancel"],
                    [1, "t", "a", "done"],
                    [1, "z", "a", "done"],
                    [1, "t", "a", "cancel"],
                    [1, "t", "b", "cancel"],
                    [1, "b", "b", "cancel"],
                    [1, "t", "c", "cancel"],
                ],
            ),
            result([], ["t", "b"], ["z"], 0, 3, 4, 1)
            if strict
            else result(["t", "z"], ["b"], [], 5, 0, 2, 4),
        ),
    ]
    if strict:
        # Keep the existing final case as the repeated input for the replay check.
        cases.insert(
            -1,
            (
                "nonconsecutive_agreement",
                args(
                    "d?0",
                    [2],
                    [
                        [1, "d", "a", "done"],
                        [1, "d", "b", "cancel"],
                        [1, "d", "c", "done"],
                    ],
                ),
                result(["d"], [], [], 2, 0, 0, 0),
            ),
        )
    return _stage(
        6,
        "Require independent catalog receipts"
        if strict
        else "Settle repair receipts and refunds",
        "Match worker receipts to dispatched tickets and reconcile the credit ledger.",
        "settle(attempts, requires, lanes, budgets, events)",
        f"""
        Use the stage 5 dispatch plan as issued. Process events in list order,
        each `[wave, ticket, worker, kind]` with an integer and three strings.
        Reject an event unless the ticket was sent in that exact wave (one-based),
        worker is nonempty, kind is `done` or `cancel`, the worker has no accepted
        vote yet for this ticket and the ticket has no final decision. Rejections
        have no other effect. {rule}

        Return a dict. List dispatched tickets once each in overall dispatch order
        under `done`, `cancel` or `open`. Report units under `spent` (done),
        `reserved` (open), `credit` (final balance plus cancellations), and `expired`
        (unchanged). Together they must equal the total grants. Never redistribute
        refunds. Include `rejected`, the count of rejected events.

        Example: `settle({", ".join(map(repr, example))})` returns `{answer!r}`.
        """,
        reference,
        alternative,
        wrong,
        cases,
        (example, answer),
    )


def build(history: str) -> dict[str, str]:
    """Build the last node on an adaptive path without rebuilding its ancestors."""
    if (
        not isinstance(history, str)
        or not 1 <= len(history) <= 6
        or set(history) - {"a", "b"}
    ):
        raise ValueError("Expected one to six catalog choices from a and b")
    if len(history) == 1:
        return _first(history)
    if len(history) == 2:
        return _second(history)
    if len(history) == 3:
        return _third(history)
    if len(history) == 4:
        return _fourth(history)
    if len(history) == 5:
        return _fifth(history)
    stage = _sixth(history)
    if history == "aababa":
        stage["contract"] += "\n" + _block("""
            Each attempt has its own probes. Group outcomes by ticket, even
            when different tickets request the same snapshot ID. An `add`
            update identifies the ID to look for. Only a successful read
            supplies evidence. For example, suppose tickets `red` and `blue`
            each have one attempt with updates `[["add", 17]]`. A probe
            `[[17], True]` for `red` gives `landed` and `close`. For `blue`,
            probes `[[[], False], [[], True]]` end in an available empty
            snapshot, giving `missing` and `retry` after two reads.

            In stage 3, only open tickets have worklist rows. A stage 2
            decision of `close` can satisfy a prerequisite but never produces
            a row, even when that ticket has prerequisites of its own. In the
            example above, if `blue` requires `red` and `red` has no prerequisites,
            the entire worklist is `[("blue", "retry", 3)]`.

            The last field in `[fresh, available]` says whether the read
            succeeded. It is not the outcome of the update. For a single
            probe and the update `["add", 17]`, the possibilities are:

            | Probe | Preview outcome | Attempt | Action if the only attempt |
            | --- | --- | --- | --- |
            | `[[], False]` | error dict with `unknown` and `cause` | unknown | review |
            | `[[], True]` | False | missing | retry |
            | `[[18], True]` | False | missing | retry |
            | `[[17], True]` | True | landed | close |

            An unavailable read adds one to the read count and supplies no
            vote. The first available read decides the attempt, even if the
            snapshot is empty. Two attempts that both end with successful
            empty reads are both missing. Sum their reads before adding the
            single retry unit for the ticket. An attempt with only unavailable
            reads is unknown, regardless of the supplied snapshots.
        """)
    return stage
