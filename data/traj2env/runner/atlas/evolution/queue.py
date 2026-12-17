"""Reproducible queue extensions for Tasksmith's solution-first operator."""

from __future__ import annotations

import re
from pprint import pformat
from textwrap import dedent, indent


def _source(code: str) -> str:
    return dedent(code).strip() + "\n"


def _stage1(mode: str) -> dict[str, str]:
    strict = mode == "b"
    reference = _source(
        """
        from app import preview


        def snapshot(policies, records, now):
            result = dict(ready=[], rejected=0, duplicates=0, future=0, expired=0)
            grouped = {}
            for queue, key, sent in records:
                if not key or queue not in policies:
                    result["rejected"] += 1
                    continue
                grouped.setdefault((queue, key), []).append(sent)
            for (queue, key), attempts in grouped.items():
                CONFLICT_RULE
                result["duplicates"] += len(attempts) - 1
                sent = max(attempts)
                if sent / 1000 > now:
                    result["future"] += 1
                elif preview(policies, queue, sent, [now])[0]:
                    result["ready"].append((queue, key, sent))
                else:
                    result["expired"] += 1
            result["ready"].sort(key=lambda r: (r[2] / 1000 + policies[r[0]], r[0], r[1]))
            return result
        """
    ).replace(
        "        CONFLICT_RULE\n",
        (
            "        if len(set(attempts)) > 1:\n"
            '            result["rejected"] += len(attempts)\n'
            "            continue\n"
        )
        if strict
        else "",
    )
    alternative = _source(
        """
        from itertools import groupby
        from app import preview


        def snapshot(policies, records, now):
            groups = groupby(sorted(records), key=lambda row: row[:2])
            live = []
            rejected = duplicates = expired = future = 0
            for (queue, key), members in groups:
                batch = list(members)
                if not key or queue not in policiesDISAGREEMENT:
                    rejected += len(batch)
                    continue
                duplicates += len(batch) - 1
                row = batch[-1]
                if row[2] / 1000 > now:
                    future += 1
                elif not preview(policies, queue, row[2], [now])[0]:
                    expired += 1
                else:
                    live.append((policies[queue] + row[2] / 1000, row))
            return {"ready": [row for _, row in sorted(live)], "expired": expired,
                    "future": future, "rejected": rejected, "duplicates": duplicates}
        """
    ).replace("DISAGREEMENT", " or batch[0][2] != batch[-1][2]" if strict else "")
    # The negative control either keeps the earliest resend or rejects even exact copies.
    wrong = (
        reference.replace("len(set(attempts)) > 1", "len(attempts) > 1")
        if strict
        else reference.replace("max(attempts)", "min(attempts)")
    )
    rule = (
        "If a group contains different sent_ms values, reject every row in that "
        "group, even exact repeats. None counts as a duplicate. Otherwise keep one copy."
        if strict
        else "Keep the greatest sent_ms in each group even if it is in the future. "
        "Keep just one copy on a tie."
    )
    example = (
        "rejects both rows and has no ready items"
        if strict
        else "returns ready list `[('q', 'x', 750)]` and one duplicate"
    )
    contract = f"""# Delivery snapshot

`app.stage1.snapshot(policies, records, now) -> dict` works at one clock value in seconds.
Use the preview policy map with nonnegative durations. Records are a list of
`(queue, key, sent_ms)` tuples of two strings and a numeric timestamp in milliseconds.
Do not change the inputs.

Reject rows with an unknown queue or empty key. Group the rest by (queue, key).
{rule} Count all discarded copies from accepted groups as duplicates.

For each retained row, count a send time strictly after now as future. Of the rest,
preview decides availability. Count unavailable items as expired. Return exactly
`ready` (the list of available tuples), plus integer row counts `future`, `expired`,
`rejected` and `duplicates`, including zeros. The counts plus ready length must
account for every input. Sort ready by increasing expiry in seconds, breaking
ties by queue then key in ascending string order.

At now=1 with policies `{{'q': 1}}`, input `[('q', 'x', 750), ('q', 'x', 0)]`
{example}. An item sent at 1000 ms with retention zero is already expired at now=1.
"""
    conflict = (
        "dict(ready=[], rejected=3, duplicates=0, future=0, expired=0)"
        if strict
        else "dict(ready=[('q', 'x', 750)], rejected=0, duplicates=2, future=0, expired=0)"
    )
    late = (
        "dict(ready=[], rejected=2, duplicates=0, future=0, expired=0)"
        if strict
        else "dict(ready=[], rejected=0, duplicates=1, future=1, expired=0)"
    )
    tests = (
        _source(
            """
        def test_s1_conservation():
            from app import stage1
            rows = [('q', 'x', 1000), ('z', 'y', 1000), ('q', '', 0), ('q', 'x', 1000),
                    ('q', 'k', 0), ('q', 'a', 1001)]
            result = stage1.snapshot({'q': 1}, rows, 1)
            assert result == dict(ready=[('q', 'x', 1000)], rejected=2, duplicates=1,
                                  future=1, expired=1)


        def test_s1_resend():
            from app import stage1
            rows = [('q', 'x', 750), ('q', 'x', 0), ('q', 'x', 750)]
            assert stage1.snapshot({'q': 1}, rows, 1) == CONFLICT


        def test_s1_resend_across_now():
            from app import stage1
            rows = [('q', 'key', 0), ('q', 'key', 2000)]
            assert stage1.snapshot({'q': 3}, rows, 1) == LATE


        def test_s1_expiry_order_and_identity():
            from app import stage1
            rows = [('b', 'same', 0), ('a', 'same', 1000), ('a', 'k', 1000), ('b', 'z', -250)]
            assert stage1.snapshot({'a': 1, 'b': 2}, rows, 1)['ready'] == [
                rows[3], rows[2], rows[1], rows[0]]


        def test_s1_exact_edge():
            from app import stage1
            rows = [('zero', 'u', 500), ('q', 'x', 250), ('q', 'y', 250.5)]
            assert stage1.snapshot({'zero': 0, 'q': .25}, rows, .5) == dict(
                ready=[rows[2]], expired=2, future=0, rejected=0, duplicates=0)


        def test_s1_lossless_replay():
            from app import stage1
            policies = {'q': 2}
            rows = [('q', 'b', 750), ('q', 'a', 250), ('n', 'x', 0), ('n', 'x', 0)]
            original = rows.copy()
            for _ in range(2):
                assert stage1.snapshot(policies, rows, 1) == dict(
                    ready=[original[1], original[0]], expired=0, future=0, rejected=2, duplicates=0)
                assert rows == original and policies == {'q': 2}
        """
        )
        .replace("CONFLICT", conflict)
        .replace("LATE", late)
    )
    public = _source(
        """
        def test_s1_public_snapshot():
            from app import stage1
            rows = [('q', 'done', 0), ('q', 'ok', 500), ('q', 'ok', 500), ('q', 'later', 2000)]
            assert stage1.snapshot({'q': 1}, rows, 1) == {
                'ready': [('q', 'ok', 500)], 'duplicates': 1, 'expired': 1, 'future': 1, 'rejected': 0}
        """
    )
    return {
        "title": "Quarantine conflicting sends"
        if strict
        else "Resolve resends before dispatch",
        "summary": (
            "Build an expiry-ordered snapshot that rejects conflicting send times for the same key."
            if strict
            else "Build an expiry-ordered snapshot using the latest send per queue and key."
        ),
        "contract": contract,
        "stub": _source(
            """
            def snapshot(policies, records, now):
                '''Classify every physical record and order deliverable messages.'''
                raise NotImplementedError
            """
        ),
        "reference": reference,
        "alternative": alternative,
        "wrong": wrong,
        "tests": tests,
        "public": public,
    }


def build(history: str) -> dict[str, str]:
    """Author the new queue stage for a selected lineage."""
    if not isinstance(history, str) or not re.fullmatch("[ab]{1,6}", history):
        raise ValueError("Expected one to six sibling choices")
    return (_stage1, _stage2, _stage3, _stage4, _stage5, _stage6)[len(history) - 1](
        history
    )


def _cases(n, func, cases):
    """Render behavior-only test fixtures with no shared state between stages."""
    result = []
    for name, args, expected in cases:
        argv = indent(pformat(args, width=74, sort_dicts=False), " " * 13).lstrip()
        answer = indent(
            pformat(expected, width=72, sort_dicts=False), " " * 15
        ).lstrip()
        result.append(
            f"def test_s{n}_{name}():\n"
            "    from copy import deepcopy\n"
            f"    from app import stage{n}\n"
            f"    inputs = {argv}\n"
            f"    expected = {answer}\n"
            "    saved = deepcopy(inputs)\n"
            f"    assert stage{n}.{func}(*inputs) == expected\n"
            "    assert inputs == saved\n"
        )
    return "\n\n".join(result)


def _stage2(history: str) -> dict[str, str]:
    atomic = history[-1] == "b"
    title = "Atomic queue dispatch" if atomic else "Fair dispatch rounds"
    summary = (
        "Dispatch each ready queue as an indivisible batch under local and global capacity limits."
        if atomic
        else "Allocate ready messages across queues in fair rounds under local and global limits."
    )
    rule = (
        "Dispatch an entire queue or none of it. Visit queues once in order of their "
        "first ready row. Send all the queue's ready rows together, in their relative order, "
        "only if they fit both limits. Skip an oversized queue and continue with smaller ones."
        if atomic
        else "Allocate in rounds. Round one considers the first ready row of each queue, "
        "round two the second, and so on. Within each round follow the rows' relative "
        "order in ready. Skip a queue once its limit is reached. Stop at capacity."
    )
    contract = f"""# {title}

`app.stage2.dispatch(policies, records, now, limits, capacity) -> dict`

Use the ready list from the stage 1 snapshot. Capacity is a nonnegative integer
number of messages across all queues. Limits maps queue names to nonnegative
integer message caps for this dispatch. Missing entries impose no extra cap.
Ignore limits for queues without ready rows. Preserve all inputs.

{rule}

Return exactly `sent` (list of tuples in dispatch order), `deferred` (every
remaining ready tuple in original ready order) and `remaining` (unused global
capacity). Each ready row appears once between the lists.

Given ready order a1, a2, b1, no local limits and capacity 2, send
{"a1 and a2 together" if atomic else "a1 then b1"}. With capacity 0 defer all three.
"""
    stub = _source(
        """
        def dispatch(policies, records, now, limits, capacity):
            '''Schedule ready messages for one dispatch window.'''
            raise NotImplementedError
        """
    )
    prefix = _source(
        """
        from app.stage1 import snapshot


        def dispatch(policies, records, now, limits, capacity):
            ready = snapshot(policies, records, now)["ready"]
        """
    )
    scheduler = _source(
        """
        groups = {}
        for row in ready:
            groups.setdefault(row[0], []).append(row)
        sent = []
        for q, rows in groups.items():
            if len(sent) + len(rows) > capacity:
                continue
            if len(rows) <= limits.get(q, capacity):
                sent.extend(rows)
        """
        if atomic
        else """
        positions = {}
        candidates = []
        for i, row in enumerate(ready):
            q = row[0]
            rank = positions.get(q, 0)
            positions[q] = rank + 1
            if rank < limits.get(q, capacity):
                candidates.append((rank, i, row))
        sent = [item[2] for item in sorted(candidates)[:capacity]]
        """
    )
    suffix = _source(
        """
        chosen = set(sent)
        return {"sent": sent, "deferred": [r for r in ready if r not in chosen],
                "remaining": capacity - len(sent)}
        """
    )
    reference = prefix + indent(scheduler + suffix, "    ")
    alternative = prefix + indent(
        _source(
            """
        left = capacity
        sent, deferred = [], []
        accepted = {}
        for row in ready:
            q = row[0]
            if q not in accepted:
                batch = [r for r in ready if r[0] == q]
                accepted[q] = len(batch) <= min(left, limits.get(q, left))
                if accepted[q]:
                    sent += batch
                    left -= len(batch)
            if not accepted[q]:
                deferred.append(row)
        return dict(sent=sent, deferred=deferred, remaining=left)
        """
            if atomic
            else """
        pool = list(ready)
        sent = []
        allowances = dict(limits)
        while pool and len(sent) < capacity:
            seen = set()
            for row in pool.copy():
                q = row[0]
                if q in seen:
                    continue
                seen.add(q)
                pool.remove(row)
                if allowances.get(q, capacity):
                    sent.append(row)
                    if len(sent) == capacity:
                        break
                    if q in allowances:
                        allowances[q] -= 1
        return dict(sent=sent, deferred=[r for r in ready if r not in sent],
                    remaining=capacity - len(sent))
        """
        ),
        "    ",
    )
    wrong = (
        reference.replace("continue", "break")
        if atomic
        else reference.replace("(rank, i, row)", "(i, rank, row)")
    )

    x, y, z, w = ("a", "x", 0), ("a", "y", 100), ("b", "z", 200), ("a", "w", 300)
    policies = {"a": 4, "b": 4}

    def case(name, rows, limits, cap, sent, deferred):
        return (
            name,
            (policies, rows, 1, limits, cap),
            {"sent": sent, "deferred": deferred, "remaining": cap - len(sent)},
        )

    conflict = [] if history[0] == "b" else [("a", "x", 1000)]
    tests = (
        _cases(
            2,
            "dispatch",
            [
                case(
                    "priority",
                    [z, y, x],
                    {},
                    2,
                    [x, y] if atomic else [x, z],
                    [z] if atomic else [y],
                ),
                case("zero", [w, x, z, y], {}, 0, [], [x, y, z, w]),
                case(
                    "queue_cap",
                    [x, y, z],
                    {"a": 1},
                    6,
                    [z] if atomic else [x, z],
                    [x, y] if atomic else [y],
                ),
                case(
                    "fits_later_queue",
                    [x, y, z],
                    {},
                    1,
                    [z] if atomic else [x],
                    [x, y] if atomic else [y, z],
                ),
                case(
                    "order",
                    [w, x, z, y],
                    {},
                    4,
                    [x, y, w, z] if atomic else [x, z, y, w],
                    [],
                ),
                case(
                    "resolved_input",
                    [x, ("a", "x", 1000), ("b", "u", 1001), ("c", "x", 1000)],
                    {"c": 0},
                    7,
                    conflict,
                    [],
                ),
            ],
        )
        + "\n\n"
        + _source(
            """
        def test_s2_replay():
            from app import stage2
            rows = [('s', 'y', 0), ('s', 'x', 0)]
            limits = {'s': 2}
            for _ in range(2):
                assert stage2.dispatch({'s': 1}, rows, 0, limits, 2)['sent'] == [
                    ('s', 'x', 0), ('s', 'y', 0)]
                assert limits == {'s': 2} and rows == [('s', 'y', 0), ('s', 'x', 0)]
        """
        )
    )
    if history == "ab":
        contract += """
`records` holds raw stage 1 input tuples. First compute
`snapshot(policies, records, now)`. Only its `ready` rows can appear in
`sent` or `deferred`. Exclude unknown queues, empty keys, discarded duplicates,
future sends and expired items from both lists. A queue is known exactly
when it has a policy. An entry in `limits` cannot add a policy.

A known queue with a zero limit keeps all of its ready rows in `deferred`.
An unknown queue has no ready rows, regardless of its limit. For example, with
policies for queues p and r, a record for s is rejected by the snapshot even
if the caller supplies a limit for s.
"""
        tests += "\n\n" + _source(
            """
        def test_s2_policy_membership_and_dispatch_limits():
            from app.stage2 import dispatch
            rows = [('c', 'm', 500), ('q', 'n', 750)]
            assert dispatch({'q': 2}, rows, 1, {'c': 0}, 3) == {
                'sent': [('q', 'n', 750)], 'deferred': [], 'remaining': 2}
            assert dispatch({'c': 2, 'q': 2}, rows, 1, {'c': 0}, 3) == {
                'sent': [('q', 'n', 750)], 'deferred': [('c', 'm', 500)], 'remaining': 2}
            assert dispatch({'c': 2, 'q': 2}, rows, 1, {}, 3) == {
                'sent': [('c', 'm', 500), ('q', 'n', 750)], 'deferred': [], 'remaining': 1}
        """
        )
    public = _cases(
        2,
        "dispatch",
        [
            case("public_cap", [z, x], {"a": 0}, 3, [z], [x]),
            case(
                "public_policy",
                [y, x, z],
                {},
                2,
                [x, y] if atomic else [x, z],
                [z] if atomic else [y],
            ),
        ],
    )
    return {
        "title": title,
        "summary": summary,
        "contract": contract,
        "stub": stub,
        "reference": reference,
        "alternative": alternative,
        "wrong": wrong,
        "tests": tests,
        "public": public,
    }


def _stage3(history: str) -> dict[str, str]:
    lock = history[-1] == "b"
    title = "Lock final receipts" if lock else "Reconcile receipt corrections"
    summary = (
        "Settle deliveries by locking each key on its first terminal receipt and auditing later reports."
        if lock
        else "Settle dispatches in send order while honoring corrections to earlier delivery receipts."
    )
    rule = (
        "The first ack or drop is final. Ignore and count all later receipts "
        "for that identity, even repeats. Earlier retries are accepted."
        if lock
        else "The last valid receipt wins, even a retry that reverses an earlier ack or drop. "
        "Superseded valid receipts are accepted."
    )
    contract = f"""# {title}

`app.stage3.settle(policies, records, now, limits, capacity, receipts) -> dict`

Use stage 2 dispatch for this window. Receipts are an ordered list of
`(queue, key, status)` string tuples. Ignore a receipt if its (queue, key) was
not sent this window or if status is outside `ack`, `drop`, `retry`. Count each
ignored receipt once. A send without a valid receipt defaults to retry.

{rule}

Return exactly `decisions` (list of (record tuple, final status) pairs in sent
order), `deferred` (the dispatch's unchanged deferred list), and `ignored`
(the integer count above). Leave inputs unchanged.

For a single sent identity, reports retry, ack, retry give
{"ack with one ignored report" if lock else "retry with zero ignored reports"}.
A report for any deferred key always adds one to ignored.
"""
    if history in ("aaa", "aab"):
        contract += """
## Inputs across the three stages

Callers pass the same raw `records` format to `snapshot`, `dispatch` and
`settle`. A send timestamp `sent_ms` can be negative or fractional. The
nonnegative duration in stage 1 is the retention policy. For example, a send
at -500 ms with one second of retention expires at 0.5 seconds.

`dispatch` computes the stage 1 snapshot from those raw records. It keeps
the latest send per (queue, key) and schedules only the resulting ready rows.
Unknown queues, empty keys, discarded copies, future sends and expired items
appear in neither `sent` nor `deferred`.

`settle` uses the result of `dispatch(policies, records, now, limits, capacity)`
with all five arguments unchanged. Both the per-queue limits and the global
capacity apply before any receipts. A zero limit defers every ready row of
that queue, even with spare capacity. Ignore and count receipts for those rows.
"""
    stub = _source(
        """
        def settle(policies, records, now, limits, capacity, receipts):
            '''Resolve per-send outcomes in one dispatch window.'''
            raise NotImplementedError
        """
    )
    prefix = _source(
        """
        from app.stage2 import dispatch


        def settle(policies, records, now, limits, capacity, receipts):
            plan = dispatch(policies, records, now, limits, capacity)
        """
    )
    reference = prefix + indent(
        _source(
            """
        states = {row[:2]: "retry" for row in plan["sent"]}
        ignored = 0
        for q, k, status in receipts:
            pair = (q, k)
            if pair not in states or status not in {"ack", "drop", "retry"}LOCKED:
                ignored += 1
            else:
                states[pair] = status
        return {"decisions": [(row, states[row[:2]]) for row in plan["sent"]],
                "deferred": plan["deferred"], "ignored": ignored}
        """
        ),
        "    ",
    ).replace("LOCKED", ' or states[pair] != "retry"' if lock else "")
    alternative = prefix + indent(
        _source(
            """
        results = []
        accepted = 0
        for row in plan["sent"]:
            outcome = "retry"
            for reply in receipts:
                if reply[:2] == row[:2] and reply[2] in ("ack", "retry", "drop"):
                    outcome = reply[2]
                    accepted += 1
                    STOP
            results.append((row, outcome))
        return dict(decisions=results, deferred=plan["deferred"], ignored=len(receipts)-accepted)
        """
        ),
        "    ",
    ).replace(
        "                STOP\n",
        '                if outcome != "retry":\n                    break\n'
        if lock
        else "",
    )
    wrong = (
        reference.replace(' or states[pair] != "retry"', "")
        if lock
        else reference.replace(
            "if pair not in states",
            'if states.get(pair) != "retry" or pair not in states',
        )
    )
    x, y, z = ("a", "x", 0), ("a", "y", 100), ("b", "x", 200)
    ack, retry, drop = [("a", "x", status) for status in ("ack", "retry", "drop")]
    bad, other = ("a", "x", "ACK"), ("b", "x", "ack")

    def case(name, rows, cap, receipts, decisions, deferred, ignored):
        return (
            name,
            ({"a": 4, "b": 4}, rows, 1, {}, cap, receipts),
            {"decisions": decisions, "deferred": deferred, "ignored": ignored},
        )

    atomic = history[1] == "b"
    tests = _cases(
        3,
        "settle",
        [
            case("no_receipts", [z, x], 2, [], [(x, "retry"), (z, "retry")], [], 0),
            case(
                "conflict",
                [x],
                1,
                [retry, drop, ack, retry],
                [(x, "drop" if lock else "retry")],
                [],
                2 if lock else 0,
            ),
            case(
                "key_scope",
                [x, z],
                2,
                [other, bad, drop, ("c", "x", "drop")],
                [(x, "drop"), (z, "ack")],
                [],
                2,
            ),
            case(
                "blocked",
                [z, y, x],
                2,
                [other, ("a", "y", "drop")],
                [(x, "retry"), (y, "drop") if atomic else (z, "ack")],
                [z] if atomic else [y],
                1,
            ),
            case("empty", [], 1, [other, bad], [], [], 2),
            case(
                "repeat",
                [x],
                1,
                [retry, retry, ack, bad, ack],
                [(x, "ack")],
                [],
                2 if lock else 1,
            ),
        ],
    )
    if history[0] == "a":
        tests += "\n\n" + _cases(
            3,
            "settle",
            [
                (
                    "queue_limit",
                    ({"a": 4, "b": 4}, [x, y, z], 1, {"a": 0}, 2, [ack, other]),
                    {"decisions": [(z, "ack")], "deferred": [x, y], "ignored": 1},
                )
            ],
        )
    public = _cases(
        3,
        "settle",
        [
            case(
                "public_receipts",
                [x],
                1,
                [retry, ack, retry],
                [(x, "ack" if lock else "retry")],
                [],
                1 if lock else 0,
            ),
        ],
    )
    return {
        "title": title,
        "summary": summary,
        "contract": contract,
        "stub": stub,
        "reference": reference,
        "alternative": alternative,
        "wrong": wrong,
        "tests": tests,
        "public": public,
    }


def _stage4(history: str) -> dict[str, str]:
    cool = history[-1] == "b"
    title = "Retry cooldown" if cool else "Retry and dead-letter replay"
    summary = (
        "Replay settlement with one full tick of cooldown after each retry, while retaining normal expiry."
        if cool
        else "Replay settlement across ticks, tracking attempts until acknowledgment, expiry or dead-lettering."
    )
    rule = (
        "Otherwise a retry must sit out the very next tick, even at the same clock value. "
        "Apply expiry to resting rows too. Exclude them before applying dispatch limits. "
        "Receipts for resting rows count as ignored."
        if cool
        else "Otherwise a retry is eligible as soon as the next tick, even at the same clock value."
    )
    contract = f"""# {title}

`app.stage4.run(policies, records, limits, ticks, max_attempts) -> dict`

Ticks are a nonempty list of `(now, capacity, receipts)` tuples in nondecreasing
seconds. All records have been sent by the first tick. No new inputs arrive.
Leave inputs unchanged. At each tick evaluate the stage 1 snapshot of pending
records (initially the input), removing rejects, duplicates and expirations
permanently. Apply stage 3 settlement to eligible ready rows with fresh limits
per tick. Deferred items stay pending.

Count attempts per (queue, key) only when dispatched. Remove ack and drop
outcomes permanently. A retry on attempt max_attempts (positive integer)
also leaves permanently as dead. {rule}

Return exactly these fields

- `dispatches` holds one list of sent record tuples per tick in dispatch order.
- `acked` lists acknowledged rows. `dead` lists drops and retries at the ceiling.
  Both list tuples in tick then dispatch order.
- `pending` lists all survivors in final snapshot order, including resting rows.
- `rejected`, `duplicates`, `expired` and `ignored` count totals across ticks.

For a live key at three unit-capacity ticks with no receipts and max_attempts=2,
it reaches dead on tick {"three" if cool else "two"}. Acknowledgment on its second send still succeeds.
"""
    if history == "aaba":
        contract += """
The `rejected` and `duplicates` counts are disjoint. Only records with an
unknown queue or an empty key count toward `rejected`. For each valid
(queue, key), every copy discarded by stage 1 counts only toward `duplicates`.
The retained record can still expire independently.

The first-tick restriction applies only to replay. Standalone snapshot,
dispatch and settlement calls can receive future records. Compare time
in seconds. A retained row with `sent_ms / 1000 > now` is future even
when its expiry is later. It is absent from ready, sent and deferred.
For example, at now=2, a send at 2000 ms has arrived and a send at
2001 ms has yet to arrive.
"""
    stub = _source(
        """
        def run(policies, records, limits, ticks, max_attempts):
            '''Replay delivery windows under an attempt limit.'''
            raise NotImplementedError
        """
    )
    prefix = _source(
        """
        from app.stage1 import snapshot
        from app.stage3 import settle


        def run(policies, records, limits, ticks, max_attempts):
        """
    )
    reference = prefix + indent(
        _source(
            """
        tally = dict(dispatches=[], acked=[], dead=[], pending=records,
                     rejected=0, duplicates=0, expired=0, ignored=0)
        attempts = {}
        resting = set()
        for now, capacity, receipts in ticks:
            view = snapshot(policies, tally["pending"], now)
            for name in ("rejected", "duplicates", "expired"):
                tally[name] += view[name]
            rows = [r for r in view["ready"] if r not in resting]
            result = settle(policies, rows, now, limits, capacity, receipts)
            tally["ignored"] += result["ignored"]
            tally["dispatches"].append([row for row, status in result["decisions"]])
            finished = set()
            resting = set()
            for row, status in result["decisions"]:
                identity = row[:2]
                attempts[identity] = attempts.get(identity, 0) + 1
                if status == "retry" and attempts[identity] < max_attempts:
                    COOLDOWN
                    continue
                finished.add(row)
                tally["acked" if status == "ack" else "dead"].append(row)
            tally["pending"] = [row for row in view["ready"] if row not in finished]
        return tally
        """
        ),
        "    ",
    ).replace(
        "                COOLDOWN\n",
        "                resting.add(row)\n" if cool else "",
    )
    alternative = prefix + indent(
        _source(
            """
        from collections import Counter
        totals, attempts, available = Counter(), Counter(), {}
        acked, dead, log = [], [], []
        pending = records
        for step, (now, slots, reports) in enumerate(ticks):
            snap = snapshot(policies, pending, now)
            totals.update({k: snap[k] for k in ("expired", "rejected", "duplicates")})
            pool = [r for r in snap["ready"] if available.get(r, 0) <= step]
            result = settle(policies, pool, now, limits, slots, reports)
            totals["ignored"] += result["ignored"]
            sent = []
            pending = snap["ready"].copy()
            for row, outcome in result["decisions"]:
                sent.append(row)
                attempts[row] += 1
                if outcome == "ack":
                    acked.append(row)
                elif outcome == "drop" or attempts[row] == max_attempts:
                    dead.append(row)
                else:
                    available[row] = step + OFFSET
                    continue
                pending.remove(row)
            log.append(sent)
        return dict(totals, dispatches=log, acked=acked, dead=dead, pending=pending)
        """
        ),
        "    ",
    ).replace("OFFSET", "2" if cool else "1")
    wrong = (
        reference.replace("                resting.add(row)\n", "")
        if cool
        else reference.replace(" < max_attempts", " <= max_attempts")
    )
    x, y, z = ("a", "x", 0), ("a", "y", 100), ("b", "z", 200)
    ack = ("a", "x", "ack")
    tick = (1, 1, [])

    def case(
        name,
        rows,
        ticks,
        cap,
        log,
        *,
        acked=(),
        dead=(),
        pending=(),
        rejected=0,
        duplicates=0,
        expired=0,
        ignored=0,
        limits=None,
    ):
        return (
            name,
            ({"a": 4, "b": 4}, rows, limits or {}, ticks, cap),
            {
                "dispatches": log,
                "acked": list(acked),
                "dead": list(dead),
                "pending": list(pending),
                "rejected": rejected,
                "duplicates": duplicates,
                "expired": expired,
                "ignored": ignored,
            },
        )

    atomic = history[1] == "b"
    locked = history[2] == "b"
    tests = _cases(
        4,
        "run",
        [
            case(
                "retry_ceiling",
                [x],
                [tick] * 3,
                2,
                [[x], [], [x]] if cool else [[x], [x], []],
                dead=[x],
            ),
            case(
                "edge_expiry",
                [x, x, ("other", "k", 1)],
                [tick, (4, 1, [ack])],
                3,
                [[x], []],
                duplicates=1,
                rejected=1,
                expired=1,
                ignored=1,
            ),
            case(
                "late_report",
                [x],
                [tick, (2, 1, [ack])],
                2,
                [[x], []] if cool else [[x], [x]],
                acked=[] if cool else [x],
                pending=[x] if cool else [],
                ignored=int(cool),
            ),
            case(
                "terminal_precedence",
                [x],
                [(1, 1, [ack, ("a", "x", "drop")])],
                1,
                [[x]],
                acked=[x] if locked else [],
                dead=[] if locked else [x],
                ignored=int(locked),
            ),
            case(
                "deferrals",
                [z, y, x],
                [(1, 2, []), tick],
                1,
                [[x, y], [z]] if atomic else [[x, z], [y]],
                dead=[x, y, z] if atomic else [x, z, y],
            ),
            case(
                "capacity_release",
                [z, x],
                [tick, (2, 1, [("b", "z", "ack")])],
                3,
                [[x], [z]] if cool else [[x], [x]],
                acked=[z] if cool else [],
                pending=[x] if cool else [x, z],
                ignored=0 if cool else 1,
            ),
            case(
                "unspent", [z, x], [(1, 0, [ack])], 1, [[]], pending=[x, z], ignored=1
            ),
        ],
    )
    if history[0] == "a":
        tests += "\n\n" + _cases(
            4,
            "run",
            [
                case(
                    "fresh_caps",
                    [x, y],
                    [(1, 2, [("a", "x", "drop")]), (2, 2, [("a", "y", "ack")])],
                    2,
                    [[], []] if atomic else [[x], [y]],
                    limits={"a": 1},
                    acked=[] if atomic else [y],
                    dead=[] if atomic else [x],
                    pending=[x, y] if atomic else [],
                    ignored=2 if atomic else 0,
                )
            ],
        )
    public = _cases(
        4,
        "run",
        [
            case(
                "public_limit",
                [x],
                [tick, tick],
                2,
                [[x], []] if cool else [[x], [x]],
                dead=[] if cool else [x],
                pending=[x] if cool else [],
            ),
        ],
    )
    return {
        "title": title,
        "summary": summary,
        "contract": contract,
        "stub": stub,
        "reference": reference,
        "alternative": alternative,
        "wrong": wrong,
        "tests": tests,
        "public": public,
    }


def _stage5(history: str) -> dict[str, str]:
    restricted = history[-1] == "b"
    title = (
        "Delivery-qualified retry rebates"
        if restricted
        else "Proportional dispatch credits"
    )
    summary = (
        "Audit dispatch costs and apportion credits only to retries of messages ultimately acknowledged."
        if restricted
        else "Audit dispatch costs and divide a shared credit pool exactly across queues."
    )
    eligibility = (
        "Only retry charges of keys that finish acknowledged qualify, including "
        "the acknowledging retry itself. First sends never qualify."
        if restricted
        else "Every charge qualifies, regardless of a message's final outcome."
    )
    contract = f"""# {title}

`app.stage5.invoice(policies, records, limits, ticks, max_attempts, rates, credit) -> dict`

Use the stage 4 run. The rates mapping gives each policy queue (first, retry), both
nonnegative integer cents. Bill each dispatch of a (queue, key) pair, first
rate once then retry rate on every further send. Credit is a nonnegative
integer pool in cents. Preserve all inputs.

{eligibility} Distribute up to the total qualifying amount.
Give each queue its exact proportional share of the distributed pool based on
qualifying cents, rounded down. Allocate leftover cents one each in descending
order of fractional remainder, ties by ascending queue name. Use integer
arithmetic even for very large amounts. With zero qualifying cents, distribute
nothing. For qualifying amounts 2 and 5, a pool of 4 gives 1 and 3 cents.

Return exactly

- `lines`, a list of (queue, send count, gross cents, credit applied, net cents)
  tuples in queue name order, including idle policy queues.
- `due`, the total net cents, and `unused`, undistributed cents.
- `acked` and `pending`, respective message counts, and `lost`, the sum of
  dead, expired and rejected counts. Duplicates count in none of these.
"""
    stub = _source(
        """
        def invoice(policies, records, limits, ticks, max_attempts, rates, credit):
            '''Compute per-queue charges, shared credits and delivery totals.'''
            raise NotImplementedError
        """
    )
    prefix = _source(
        """
        from app.stage4 import run


        def invoice(policies, records, limits, ticks, max_attempts, rates, credit):
            result = run(policies, records, limits, ticks, max_attempts)
        """
    )
    reference = prefix + indent(
        _source(
            """
        from collections import Counter
        sends, gross, weights = Counter(), Counter(), Counter()
        known = set()
        acknowledged = set(result["acked"])
        for batch in result["dispatches"]:
            for row in batch:
                q = row[0]
                retry = row in known
                known.add(row)
                cost = rates[q][int(retry)]
                sends[q] += 1
                gross[q] += cost
                if QUALIFY:
                    weights[q] += cost
        total = sum(weights.values())
        used = min(total, credit)
        split = {q: divmod(used * weights[q], total or 1) for q in policies}
        rebates = {q: pair[0] for q, pair in split.items()}
        order = sorted(policies, key=lambda q: (-split[q][1], q))
        for q in order[:used-sum(rebates.values())]:
            rebates[q] += 1
        lines = [(q, sends[q], gross[q], rebates[q], gross[q]-rebates[q])
                 for q in sorted(policies)]
        return {"lines": lines, "due": sum(gross.values()) - used, "unused": credit - used,
                "acked": len(acknowledged), "pending": len(result["pending"]),
                "lost": len(result["dead"]) + result["expired"] + result["rejected"]}
        """
        ),
        "    ",
    ).replace(
        "            if QUALIFY:\n                weights[q] += cost",
        "            if retry and row in acknowledged:\n                weights[q] += cost"
        if restricted
        else "            weights[q] += cost",
    )
    alternative = prefix + indent(
        _source(
            """
        from collections import Counter
        from fractions import Fraction
        counts = Counter(r for group in result["dispatches"] for r in group)
        summary = {}
        weights = {}
        for q in sorted(policies):
            first, extra = rates[q]
            attempts = {r:n for r,n in counts.items() if r[0] == q}
            gross = sum(first + extra * (n-1) for n in attempts.values())
            summary[q] = (sum(attempts.values()), gross)
            weights[q] = WEIGHT
        spend = min(credit, sum(weights.values()))
        shares = {q: Fraction(w * spend, sum(weights.values()) or 1) for q, w in weights.items()}
        granted = {q: int(s) for q, s in shares.items()}
        ranked = sorted(shares, key=lambda q: granted[q] - shares[q])
        for q in ranked[:spend - sum(granted.values())]:
            granted[q] += 1
        rows = [(q, n, cost, granted[q], cost - granted[q]) for q, (n,cost) in summary.items()]
        return dict(lines=rows, due=sum(r[-1] for r in rows), unused=credit-spend,
                    acked=len(result["acked"]), pending=len(result["pending"]),
                    lost=sum(result[k] for k in ("expired", "rejected")) + len(result["dead"]))
        """
        ),
        "    ",
    ).replace(
        "WEIGHT",
        "sum(extra*(n-1) for r,n in attempts.items() if r in result['acked'])"
        if restricted
        else "gross",
    )
    wrong = (
        reference.replace("retry and row in acknowledged", "retry")
        if restricted
        else reference.replace("(-split[q][1], q)", "(split[q][1], q)")
    )
    x, y, z = ("a", "x", 0), ("a", "y", 100), ("b", "x", 200)
    ack = ("a", "x", "ack")
    both = [(1, 2, []), (2, 0, []), (3, 2, [ack, ("b", "x", "ack")])]
    idle = ("b", 0, 0, 0, 0)

    def case(
        name, rows, windows, a, b, pool, lines, *,
        acked=0, pending=0, lost=0, limits=None, attempts=3,
    ):
        return (
            name,
            ({"a": 4, "b": 4}, rows, limits or {}, windows, attempts, {"a": a, "b": b}, pool),
            {
                "lines": lines,
                "due": sum(r[4] for r in lines),
                "unused": pool - sum(r[3] for r in lines),
                "acked": acked,
                "pending": pending,
                "lost": lost,
            },
        )

    huge = 10**18
    single = 0 if restricted else 3
    share = 1 if restricted else 2
    retry = 4 if restricted else 9
    tests = _cases(
        5,
        "invoice",
        [
            case(
                "first_only",
                [x],
                [(1, 1, [ack])],
                (3, 2),
                (2, 1),
                20,
                [("a", 1, 3, single, 3 - single), idle],
                acked=1,
            ),
            case(
                "remainders",
                [z, x],
                both,
                (4, 2),
                (4, 5),
                4,
                [("a", 2, 6, share, 6 - share), ("b", 2, 9, 4 - share, 5 + share)],
                acked=2,
            ),
            case(
                "tie",
                [z, x],
                both,
                (2, 1),
                (2, 1),
                1,
                [("a", 2, 3, 1, 2), ("b", 2, 3, 0, 3)],
                acked=2,
            ),
            case(
                "pending_retries",
                [x, y],
                [(1, 2, []), (2, 0, []), (3, 2, [ack])],
                (1, 4),
                (0, 0),
                9,
                [("a", 4, 10, retry, 10 - retry), idle],
                acked=1,
                pending=1,
            ),
            case(
                "integer_precision",
                [x, z],
                both,
                (0, huge),
                (0, huge + 1),
                1,
                [("a", 2, huge, 0, huge), ("b", 2, huge + 1, 1, huge)],
                acked=2,
            ),
            case(
                "loss_accounting",
                [x, x, z, ("c", "k", 0)],
                [(1, 2, [("b", "x", "drop")]), (4, 1, [])],
                (3, 4),
                (1, 3),
                0,
                [("a", 1, 3, 0, 3), ("b", 1, 1, 0, 1)],
                lost=3,
            ),
            case(
                "cooldown_cost",
                [x],
                [(1, 1, []), (1, 1, [ack])],
                (2, 3),
                (1, 1),
                0,
                [("a", 1, 2, 0, 2) if history[3] == "b" else ("a", 2, 5, 0, 5), idle],
                acked=int(history[3] == "a"),
                pending=int(history[3] == "b"),
            ),
        ],
    )
    if history[0] == "a":
        # Zero-capacity ticks let both cooldown policies send on ticks 1, 3, 5 and 7.
        windows = [(1, 2, []), (1, 0, [])] * 3 + [(1, 2, [ack])]
        rebate = 9 if restricted else 11
        tests += "\n\n" + _cases(
            5,
            "invoice",
            [
                case(
                    "every_retry",
                    [x, z],
                    windows,
                    (2, 3),
                    (2, 1),
                    15,
                    [("a", 4, 11, rebate, 11 - rebate), idle],
                    limits={"b": 0},
                    attempts=4,
                    acked=1,
                    pending=1,
                )
            ],
        )
    public = _cases(
        5,
        "invoice",
        [
            case(
                "public_credits",
                [x, z],
                both,
                (0, 2),
                (0, 5),
                4,
                [("a", 2, 2, 1, 1), ("b", 2, 5, 3, 2)],
                acked=2,
            ),
        ],
    )
    return {
        "title": title,
        "summary": summary,
        "contract": contract,
        "stub": stub,
        "reference": reference,
        "alternative": alternative,
        "wrong": wrong,
        "tests": tests,
        "public": public,
    }


def _stage6(history: str) -> dict[str, str]:
    reserved = history[-1] == "b"
    title = "Reserve dedicated workers" if reserved else "Optimize the dispatch budget"
    summary = (
        "Select one distinct dispatch plan per batch under a shared budget, maximizing acknowledgments."
        if reserved
        else "Choose dispatch plans jointly across batches to maximize acknowledgments within one budget."
    )
    rule = (
        "Each plan names a dedicated worker and can serve at most one batch."
        if reserved
        else "A plan may serve any number of batches."
    )
    example = (
        "use hold on the first and open on the second, acknowledging one message for 2 cents"
        if reserved
        else "use open twice, acknowledging both messages for 7 cents"
    )
    contract = f"""# {title}

`app.stage6.choose(batches, plans, budget) -> dict or None`

Assign a plan to every batch. Batches are an ordered list of at most six
`(policies, records, ticks, rates, credit)` tuples. The plans dictionary
maps at most five string names to (limits, max_attempts) tuples. All
combinations are valid stage 5 inputs. {rule}

Each batch has its own independent invoice. Total due must fit the shared
nonnegative integer budget in cents. Among feasible assignments maximize
total acked, then minimize total lost, then minimize total due, then prefer
the lexicographically smallest tuple of plan names in batch order.

Return exactly `plans` (that tuple), `acked`, `lost`, `due` (integer totals).
Use an empty tuple and zero totals for no batches. Return None if no feasible
assignment exists. Leave inputs unchanged.

For two batches suppose open gets one acknowledgment each at 5 and 2 cents,
while hold gets none for free. All losses are zero. With 7 cents,
{example}.
"""
    stub = _source(
        """
        def choose(batches, plans, budget):
            '''Find the best feasible assignment for a set of independent invoices.'''
            raise NotImplementedError
        """
    )
    prefix = _source(
        """
        from app.stage5 import invoice


        def choose(batches, plans, budget):
        """
    )
    reference = prefix + indent(
        _source(
            """
        frontier = {(0, frozenset()): (0, 0, ())}
        for policies, rows, ticks, rates, credit in batches:
            choices = {}
            for name, (limits, cap) in plans.items():
                bill = invoice(policies, rows, limits, ticks, cap, rates, credit)
                for (spent, used), (neg, lost, path) in frontier.items():
                    total = spent + bill["due"]
                    if total > budgetREUSE_RULE:
                        continue
                    key = (total, OCCUPIED)
                    value = (neg - bill["acked"], lost + bill["lost"], path + (name,))
                    if key not in choices or value < choices[key]:
                        choices[key] = value
            frontier = choices
        if not frontier:
            return None
        neg, lost, due, names = min((a, loss, d, p) for (d, _), (a, loss, p) in frontier.items())
        return dict(plans=names, acked=-neg, lost=lost, due=due)
        """
        ),
        "    ",
    ).replace("REUSE_RULE", " or name in used" if reserved else "").replace(
        "OCCUPIED", "used | {name}" if reserved else "used"
    )
    alternative = prefix + indent(
        _source(
            """
        from itertools import product
        bills = [{name: invoice(p, rows, limits, ticks, cap, rates, credit)
                  for name, (limits, cap) in plans.items()}
                 for p, rows, ticks, rates, credit in batches]
        best = None
        for names in product(plans, repeat=len(batches)):
            DEDICATED
            paid = [options[name] for options, name in zip(bills, names)]
            cost = sum(row["due"] for row in paid)
            if cost > budget:
                continue
            score = (-sum(row["acked"] for row in paid),
                     sum(row["lost"] for row in paid), cost, names)
            if best is None or score < best:
                best = score
        if best is not None:
            return {"plans": best[3], "acked": -best[0], "lost": best[1], "due": best[2]}
        return None
        """
        ),
        "    ",
    ).replace(
        "        DEDICATED\n",
        "        if len(set(names)) < len(names):\n            continue\n"
        if reserved
        else "",
    )
    wrong = (
        reference.replace(" or name in used", "")
        if reserved
        else reference.replace("total > budget", "total > budget or name in path")
    )
    x, y = ("q", "x", 0), ("q", "y", 100)
    ack = ("q", "x", "ack")

    def batch(fee, credit=0, two=False):
        rows = [x, y] if two else [x]
        receipts = [ack, ("q", "y", "ack")] if two else [ack]
        return ({"q": 4}, rows, [(1, 2, receipts)], {"q": (fee, 1)}, credit)

    def result(names, acked, due, lost=0):
        return {"plans": names, "acked": acked, "lost": lost, "due": due}

    pair = {"open": ({}, 2), "hold": ({"q": 0}, 2)}
    solo = {"open": ({}, 2)}
    waiting = ({"q": 4}, [x], [(1, 1, []), (2, 0, []), (3, 1, [])], {"q": (2, 3)}, 0)
    two = [batch(5), batch(2)]
    mixed = (
        result(("hold", "open"), 1, 2) if reserved else result(("open", "open"), 2, 7)
    )
    tests = _cases(
        6,
        "choose",
        [
            ("competing_workers", (two, pair, 7), mixed),
            (
                "joint_budget",
                ([batch(5), batch(2, two=True)], pair, 5),
                result(("hold", "open"), 2, 4),
            ),
            ("empty", ([], {}, 0), result((), 0, 0)),
            ("impossible", ([batch(5)], solo, 4), None),
            (
                "scarcity",
                (two, solo, 12),
                None if reserved else result(("open", "open"), 2, 7),
            ),
            (
                "honor_credits",
                ([batch(5, credit=5)], solo, 0),
                result(("open",), 1, 0) if history[4] == "a" else None,
            ),
            (
                "loss_before_cost",
                ([waiting], {"once": ({}, 1), "repeat": ({}, 3)}, 8),
                result(("repeat",), 0, 5),
            ),
            (
                "stable_names",
                ([batch(2), batch(2)], {"z": ({}, 2), "a": ({}, 1)}, 4),
                result(("a", "z") if reserved else ("a", "a"), 2, 4),
            ),
            (
                "loss_count",
                ([waiting], {"once": ({}, 1)}, 2),
                result(("once",), 0, 2, 1),
            ),
        ],
    )
    if history[0] == "a":
        trio = {**pair, "reserve": ({}, 2)}
        worker = "reserve" if reserved else "open"
        tests += "\n\n" + _cases(
            6,
            "choose",
            [
                (
                    "cost_before_name",
                    ([waiting], {"a": ({}, 3), "z": ({"q": 0}, 3)}, 8),
                    result(("z",), 0, 0),
                ),
                (
                    "three_batches",
                    ([batch(6), batch(2), batch(1)], trio, 3),
                    result(("hold", "open", worker), 2, 3),
                ),
            ],
        )
    public = _cases(
        6,
        "choose",
        [
            ("public_budget", (two, pair, 7), mixed),
            ("public_shortfall", ([batch(2)], solo, 1), None),
        ],
    )
    return {
        "title": title,
        "summary": summary,
        "contract": contract,
        "stub": stub,
        "reference": reference,
        "alternative": alternative,
        "wrong": wrong,
        "tests": tests,
        "public": public,
    }
