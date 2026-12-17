"""Aggregate timing boundaries and safe board output, without starting Chromium."""

import csv
import io
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

from cloud import speed_chart as chart
from cloud.performance import _combine, _rates


def example(n, untimed=()):
    rows = []
    end = datetime(2026, 12, 16, tzinfo=UTC)
    for i, duration in enumerate([0, 3600, 1800, 600, 900, 1200][:n], 1):
        start = end if i > 1 and i not in untimed else None
        end += timedelta(seconds=duration)
        mode = {1: "early", 2: "cpu", 3: "mixed"}.get(i, "parallel")
        rows.append(
            dict(
                round=i,
                complete=True,
                mode=mode,
                start_utc=start.isoformat() if start else None,
                end_utc=end.isoformat(),
                **_rates(36, 6, duration if start else None),
                peak_graded_sessions=min(36, i * 6),
                peak_reviewers=6 if i > 2 else None,
                median_evaluation_s=200,
                jobs=["PRIVATE-job"],
                provider=dict(requests=540, http_429=1, source="PRIVATE-url"),
                attempts=dict(recorded=38, confirmed_infrastructure=2),
            )
        )
    return dict(
        rounds=rows,
        post_round_2=_combine(rows[2:], rows[1]["wall_s"] if len(rows) >= 2 else None),
        calibration=[
            dict(
                cpu_sum_s=180,
                gpu_wall_s=t,
                source="PRIVATE-input",
                sha256="PRIVATE-hash",
            )
            for t in (12, 18)
        ],
    )


@pytest.fixture
def render(monkeypatch):
    # Inspect exactly what would be sent to the offline browser.
    monkeypatch.setattr(chart, "_png", lambda html: html)

    def capture(info):
        page, data = chart.render_speed_chart(info)
        for raw in (page, data):
            assert b"PRIVATE" not in raw and b"2026-12-16" not in raw
        return page.decode(), list(csv.DictReader(io.StringIO(data.decode())))

    return capture


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_completed_rounds_only(render, n):
    info = example(n)
    if n < 6:
        info["rounds"].append(
            dict(round=n + 1, complete=False, graded=18, mode="PRIVATE")
        )
    before = deepcopy(info)
    page, rows = render(info)
    assert before == info
    assert len(rows) == n + 1 and page.count('class="plot"') == n
    assert sum(int(r["graded"]) for r in rows[:-1]) == n * 36
    assert not rows[0]["wall_s"] and not rows[0]["grades_per_hour"]
    assert float(rows[1]["speedup_vs_r2"]) == 1
    assert float(rows[2]["speedup_vs_r2"]) == 2
    assert rows[-2]["peak_graded_sessions"] == str(n * 6)
    assert rows[-2]["peak_reviewers"] == "6"
    assert rows[-1]["scope"] == "reviewer_calibration" and not rows[-1]["graded"]
    assert float(rows[-1]["median_gpu_batch_s"]) == 15
    assert float(rows[-1]["cpu_call_sum_s"]) == 180
    assert "CPU call durations summed" in page and "hardware and parallelism" in page
    assert float(rows[-1]["calibration_speedup"]) == 12
    assert "Reviewer calibration only" in page and "12.00×" in page


def test_wall_clock_weighting_includes_mixed_round(render):
    page, rows = render(example(4))
    # Two intervals at 2x and 6x give 72 trials in 40 minutes, or 3x combined.
    assert "3.00×" in page and "108.0 graded trials per hour" in page
    assert rows[2]["mode"] == "mixed" and rows[3]["mode"] == "parallel"
    assert float(rows[3]["admissions_per_hour"]) == 36


def test_no_fabricated_rates_or_benchmarks(render):
    assert chart.render_speed_chart(example(2)) is None
    info = example(4, untimed=(2, 3))
    info["calibration"] = []
    page, rows = render(info)
    assert len(rows) == 4 and "calibration" not in page
    assert not any(r["speedup_vs_r2"] for r in rows)
    assert not rows[2]["grades_per_hour"] and float(rows[3]["grades_per_hour"]) == 216
    assert "No verified comparison" in page


@pytest.mark.parametrize(
    "field,value",
    [
        ("start_utc", "2026-12-16T01:01:00+00:00"),
        ("wall_s", 120),
        ("grades_per_hour", 99),
        ("mode", "PRIVATE"),
        ("peak_reviewers", "=PRIVATE"),
        ("graded", 35),
    ],
)
def test_inconsistent_or_untrusted_measurement(render, field, value):
    info = example(3)
    info["rounds"][2][field] = value
    with pytest.raises(AssertionError):
        render(info)
