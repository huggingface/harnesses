import pytest

from cloud.analysis import classify, decisions


@pytest.mark.parametrize(
    ("status", "first", "category"),
    [
        ("graded", None, "pass"),
        ("graded", 0, "original"),
        ("graded", 1, "inherited"),
        ("graded", 2, "newest_only"),
        ("invalid_submission", 0, "invalid"),
    ],
)
def test_disjoint_grades(status, first, category):
    data = {
        "verifier_status": status,
        "round": 2,
        "reward": int(first is None),
        "tests_total": 24,
        "tests_passed": 24 if first is None else 0,
        "first_failed_stage": first,
        "original_pass": first != 0,
        "newest_stage_pass": first != 2,
    }
    assert classify(data) == category


def test_ties():
    pairs = {
        "queue": [(4, 85, 91), (6, 95, 95)],
        "catalog": [(3, 78, 100), (3, 77, 100)],
        "telemetry": [(2, 70, 100), (2, 84, 120)],
    }
    selected = {
        "queue": "queue--ts-a",
        "catalog": "catalog--ts-b",
        "telemetry": "telemetry--ts-a",
    }
    scores = []
    for family, values in pairs.items():
        for branch, (passes, n, d) in zip("ab", values, strict=True):
            scores.append(
                {
                    "id": family + "--ts-" + branch,
                    "parent": family + "--original",
                    "passed": passes,
                    "checks_passed": n,
                    "checks_total": d,
                    "trials": 6,
                }
            )
    rows = decisions({"rounds": {"1": {"selected": selected, "scores": scores}}})
    assert [r["basis"] for r in rows] == ["pass_count", "check_fraction", "id_tie"]
