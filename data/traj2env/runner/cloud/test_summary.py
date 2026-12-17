"""Prevent incomplete rounds, private data and incorrect totals reaching the board."""

import csv
import io

import pytest

from cloud.summary import CELL_NAMES, aggregate, render_figure


def example(n):
    rows = []
    scores = []
    ranked = []
    for trials, counts in [
        (42, [5, 6, 6, 6, 5, 5]),
        (36, [5, 4, 5, 5, 5, 5]),
        (42, [6, 6, 7, 6, 6, 6]),
    ]:
        ranked.append(
            {
                "cell_passes": dict(zip(CELL_NAMES, counts, strict=True)),
                "passed": sum(counts),
                "trials": trials,
            }
        )
    for i in range(1, n + 1):
        for j, cell in enumerate(CELL_NAMES):
            for task in range(6):
                ok = int(task != j or i == 1)
                rows.append(
                    {
                        "id": f"PRIVATE-{i}-{task}-{cell}",
                        "round": i,
                        "cell": cell,
                        "trace_url": "https://example.invalid",
                        "missing_paths": j,
                        "source_writes": int(j % 2 == 0),
                        "first_miss_class": "pass" if ok else "newest_only",
                        "reward": ok,
                    }
                )
            scores.append(
                {"round": i, "cell": cell, "trials": 6, "passed": 6 if i == 1 else 5}
            )
        scores.append(
            {"round": i, "cell": "all", "trials": 36, "passed": 36 if i == 1 else 30}
        )
    return {
        "audit": {"rounds": n},
        "baseline": {"ranked": ranked},
        "trials": rows,
        "scores": scores,
    }


@pytest.mark.parametrize("n", [1, 5, 6])
def test_summary(n):
    data = example(n)
    figure, csv_data = render_figure(data)
    for value in (figure, csv_data):
        assert b"PRIVATE" not in value and b"example.invalid" not in value
    reader = list(csv.DictReader(io.StringIO(csv_data.decode("utf-8-sig"))))
    assert len(reader) == 7
    assert reader[-1]["selected_baseline_passed"] == "99"
    assert reader[-1][f"round_{n}_passed"] == ("36" if n == 1 else "30")
    assert aggregate(data)["new_only"] == (n - 1) * 6
    assert reader[-1]["round_1_misses_without_writes"] == "0"
    if n > 1:
        assert reader[-1][f"round_{n}_misses_without_writes"] == "3"


def test_only_frozen_rounds():
    data = example(2)
    data["audit"]["rounds"] = 1
    assert render_figure(data) == render_figure(example(1))
    data["audit"]["rounds"] = 0
    assert render_figure(data) is None


def test_inconsistent_rows():
    data = example(2)
    data["trials"][-1]["id"] = data["trials"][0]["id"]
    with pytest.raises(AssertionError):
        render_figure(data)
    data = example(2)
    data["scores"][7]["passed"] -= 1
    data["scores"][8]["passed"] += 1
    with pytest.raises(AssertionError):
        render_figure(data)
