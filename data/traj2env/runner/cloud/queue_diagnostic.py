"""Private offline probes for queue histories. No campaign or grading imports."""

import json
import sys
from copy import deepcopy
from itertools import product
from types import ModuleType
from unittest.mock import patch

from atlas.evolution.queue import build


def _invoices(restricted):
    # Equal weights leave two cents to award, with the input in reverse name order.
    rows = [(q, "job", 0) for q in "cba"]
    ticks = [(1, 3, []), (2, 0, []), (3, 3, [(q, "job", "ack") for q in "cba"])]
    args = (dict.fromkeys("cba", 5), rows, {}, ticks, 2, dict.fromkeys("cba", (2, 1)), 2)
    lines = [("a", 2, 3, 1, 2), ("b", 2, 3, 1, 2), ("c", 2, 3, 0, 3)]
    yield "two_remainders", args, dict(lines=lines, due=7, unused=0, acked=3, pending=0, lost=0)

    # Equal keys in different queues finish with different outcomes on their retries.
    ticks = [(1, 2, []), (2, 0, []), (3, 2, [("a", "job", "ack"), ("b", "job", "drop")])]
    args = ({"a": 5, "b": 5}, rows[1:], {}, ticks, 2, dict.fromkeys("ab", (0, 3)), 2)
    lines = (
        [("a", 2, 3, 2, 1), ("b", 2, 3, 0, 3)]
        if restricted
        else [("a", 2, 3, 1, 2), ("b", 2, 3, 1, 2)]
    )
    yield "different_outcomes", args, dict(lines=lines, due=4, unused=0, acked=1, pending=0, lost=1)


def _assignments(dedicated):
    def batch(keys, ticks, credit=0):
        return ({"q": 5}, [("q", k, 0) for k in keys], ticks, {"q": (2, 3)}, credit)

    ack = ("q", "x", "ack")
    mixed = batch("xy", [(1, 2, [ack, ("q", "y", "drop")])])
    args = ([mixed], {"wait": ({"q": 0}, 1), "send": ({}, 1)}, 4)
    yield "ack_before_loss", args, dict(plans=("send",), acked=1, lost=1, due=4)

    batches = [batch("x", [(1, 1, [])]), batch("x", [(1, 1, [ack])])]
    names = ("a", "b") if dedicated else ("a", "a")
    args = (batches, {"a": ({}, 1), "b": ({}, 1)}, 4)
    yield "earlier_loss", args, dict(plans=names, acked=1, lost=1, due=4)

    retry = batch("x", [(1, 1, []), (2, 0, []), (3, 1, [ack])], credit=2)
    args = ([retry], {"retry": ({}, 2)}, 3)
    yield "retry_credit", args, dict(plans=("retry",), acked=1, lost=0, due=3)


def _mutations(history):
    if len(history) == 5:
        yield "one_leftover", "used-sum(rebates.values())", "min(1, used-sum(rebates.values()))"
        yield "policy_order_ties", "(-split[q][1], q)", "-split[q][1]"
        yield "first_rate_only", "rates[q][int(retry)]", "rates[q][0]"
        if history[-1] == "b":
            yield "ack_key_only", "row in acknowledged", "row[1] in {r[1] for r in acknowledged}"
        else:
            yield (
                "exclude_dead",
                "weights[q] += cost",
                'weights[q] += cost if row not in result["dead"] else 0',
            )
    else:
        yield "last_loss_only", 'lost + bill["lost"]', 'bill["lost"]'
        yield "ignore_credit", "ticks, cap, rates, credit)", "ticks, cap, rates, 0)"
        yield "strict_budget", "total > budget", "total >= budget"
        yield (
            "loss_before_ack",
            "neg, lost, due, names = min((a, loss, d, p)",
            "lost, neg, due, names = min((loss, a, d, p)",
        )


def _preview(policies, queue, sent_ms, clocks):
    return [sent_ms / 1000 + policies[queue] > now for now in clocks]


def _run(stages, role, probes, edit=None):
    app = ModuleType("app")
    app.__path__ = []
    app.preview = _preview
    counts = {"tests": 0, "public": 0}
    failed, missed = [], []
    with patch.dict(sys.modules, {"app": app}):
        for i, stage in enumerate(stages, 1):
            module = ModuleType(f"app.stage{i}")
            setattr(app, f"stage{i}", module)
            sys.modules[module.__name__] = module
            source = stage[role]
            if edit and i == len(stages):
                old, new = edit
                assert source.count(old) == 1, old
                source = source.replace(old, new)
            exec(source, module.__dict__)  # noqa: S102 - Only local author fixtures.
        for i, stage in enumerate(stages, 1):
            for section in counts:
                scope = {}
                exec(stage[section], scope)  # noqa: S102 - Only local author fixtures.
                cases = {k: v for k, v in scope.items() if k.startswith(f"test_s{i}_")}
                assert cases
                counts[section] += len(cases)
                for name, check in cases.items():
                    try:
                        check()
                    except AssertionError:
                        failed.append(name)
        call = app.stage5.invoice if len(stages) == 5 else app.stage6.choose
        for name, args, expected in probes:
            inputs = deepcopy(args)
            if call(*inputs) != expected or inputs != args:
                missed.append(name)
    return counts, failed, missed


def _diagnose(history):
    stages = [build(history[:i]) for i in range(1, len(history) + 1)]
    examples = _invoices if len(history) == 5 else _assignments
    probes = list(examples(history[-1] == "b"))
    roles = ("reference", "alternative")
    for role in roles:
        counts, failed, missed = _run(stages, role, probes)
        assert not failed and not missed, (history, role, failed, missed)
    result = dict(
        verified=roles, original=counts, extra=len(probes),
        caught_by_original=[], caught_only_by_extra={}, survived_both=[],
    )
    for name, old, new in _mutations(history):
        _, failed, missed = _run(stages, "reference", probes, (old, new))
        if failed:
            result["caught_by_original"].append(name)
        elif missed:
            result["caught_only_by_extra"][name] = missed
        else:
            result["survived_both"].append(name)
    return result


def main():
    if not __debug__:
        raise RuntimeError("The original checks require enabled assertions")
    report = {}
    for parent in ("aaba", "aabb"):
        for depth in (1, 2):
            for suffix in product("ab", repeat=depth):
                history = parent + "".join(suffix)
                report[history] = _diagnose(history)
    print(json.dumps({"family": "queue", "histories": report}, sort_keys=True))


if __name__ == "__main__":
    main()
