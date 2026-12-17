"""Synthetic request and grade summaries, with no model text or provider calls."""

import json
from collections import Counter
from copy import deepcopy

import pytest

from atlas.spec import CELLS
from cloud.limit_analysis import derive_limit_analysis, describe_limit_analysis


@pytest.fixture
def study():
    trials, usage = [], []

    def add(variant, cell, reward, writes, response_counts, automatic=False):
        rid = variant + "--by--" + cell
        model = CELLS[cell][1]
        trials.append(
            dict(
                id=rid,
                cell=cell,
                model=model,
                round=len(variant.split("--ts-")[1]),
                reward=reward,
                source_writes=writes,
                requests=len(response_counts),
                attempt_requests=len(response_counts),
                completion_tokens=sum(c or 0 for _, c in response_counts),
                termination="finished_without_submit" if automatic else "submitted",
            )
        )
        for i, (status, tokens) in enumerate(response_counts):
            usage.append(
                dict(
                    run=rid,
                    model=model,
                    status=status,
                    completion=tokens,
                    ts=f"2026-03-01T10:00:0{2 * i}Z",
                    finish=f"2026-03-01T10:00:0{2 * i + 1}Z",
                )
            )

    add("queue--ts-a", "pi-qwen", 0, 0, [("200", 7), ("200", 32768)], True)
    add(
        "queue--ts-a",
        "opencode-qwen",
        1,
        2,
        [("200", 32768), ("429", None), ("200", 123)],
        True,
    )
    trials[-1].update(attempt=2, attempt_requests=1)
    add("queue--ts-aa", "pi-glm", 0, 1, [("200", 32768), ("transport_error", None)])
    add("catalog--ts-aa", "pi-glm", 1, 3, [("200", None), ("200", 0)])
    # The sum equals the ceiling even though neither response does.
    add("catalog--ts-aa", "pi-qwen", 1, 4, [("200", 20000), ("200", 12768)])
    audit = dict(
        trials=len(trials),
        graded_ids=[t["id"] for t in trials],
        evaluation_requests=dict(Counter(r["status"] for r in usage)),
    )
    return dict(audit=audit, trials=trials), usage


def test_ordered_by_request_start_with_independent_missing_counts(study):
    data, usage = study
    original = deepcopy(study)
    info = derive_limit_analysis(data, reversed(usage))
    assert study == original
    assert json.loads(json.dumps(info, allow_nan=False)) == info
    overall = info["overall"]
    assert overall["all_calls"] == dict(
        requests=11, http_200=9, reported=8, at_limit=3, below_limit=5, missing=3
    )
    assert overall["final_calls"] == dict(
        requests=5, http_200=4, reported=4, at_limit=1, below_limit=3, missing=1
    )
    assert overall["non_final_calls"] == dict(
        requests=6, http_200=5, reported=4, at_limit=2, below_limit=2, missing=2
    )
    assert overall["by_final"]["at_limit"] == dict(
        trials=1,
        passed=0,
        with_source_writes=0,
        finished_without_submit=1,
        passed_without_submit=0,
    )
    assert overall["by_final"]["below_limit"] == dict(
        trials=3,
        passed=3,
        with_source_writes=3,
        finished_without_submit=1,
        passed_without_submit=1,
    )
    assert overall["by_final"]["missing"]["trials"] == 1
    assert info["by_model"][CELLS["pi-qwen"][1]]["trials"] == 3
    assert info["by_cell"]["opencode-qwen"]["final_calls"]["below_limit"] == 1
    assert info["by_round"]["2"]["final_calls"]["at_limit"] == 0
    assert info["by_round"]["2"]["non_final_calls"]["at_limit"] == 1
    prose = describe_limit_analysis(info)
    assert "32,768" in prose and "stop reason" in prose
    assert "Normal exit without submit" in prose and "Passed after such an exit" in prose
    assert f"| {CELLS['pi-qwen'][1]} | 0/1 | 2/2 | - |" in prose
    assert f"| {CELLS['pi-glm'][1]} | - | 1/1 | 0/1 |" in prose
    assert all(t["id"] not in json.dumps(info) + prose for t in data["trials"])


def test_csv_replay_preserves_reported_zero_and_missing(study):
    data, usage = study
    rows = [{k: "" if v is None else str(v) for k, v in row.items()} for row in usage]
    assert derive_limit_analysis(data, rows) == derive_limit_analysis(data, usage)


@pytest.mark.parametrize(
    "change",
    [
        "duplicate_trial",
        "duplicate_request",
        "orphan",
        "wrong_model",
        "wrong_total",
        "wrong_status_count",
        "no_requests",
        "unsettled",
        "zero_final_attempt",
    ],
)
def test_mismatched_evidence_is_rejected(study, change):
    data, usage = study
    trials = data["trials"]
    if change == "duplicate_trial":
        trials[-1] = trials[0].copy()
    elif change == "duplicate_request":
        usage[1]["ts"] = usage[0]["ts"]
    elif change == "orphan":
        usage[0]["run"] = "ungraded"
    elif change == "wrong_model":
        usage[0]["model"] = CELLS["pi-glm"][1]
    elif change == "wrong_total":
        trials[0]["completion_tokens"] += 1
    elif change == "wrong_status_count":
        data["audit"]["evaluation_requests"]["200"] += 1
    elif change == "no_requests":
        usage = usage[2:]
        data["audit"]["evaluation_requests"]["200"] -= 2
        trials[0].update(requests=0, completion_tokens=0)
    elif change == "unsettled":
        usage[-1]["finish"] = None
    elif change == "zero_final_attempt":
        trials[0]["attempt_requests"] = 0
    with pytest.raises(ValueError):
        derive_limit_analysis(data, usage)


@pytest.mark.parametrize("count", [-1, 32769, 1.5, True, "12.0", "unknown"])
def test_invalid_completion_count(study, count):
    data, usage = study
    usage[0]["completion"] = count
    with pytest.raises(ValueError):
        derive_limit_analysis(data, usage)
