"""Reconstruct throughput without a live provider, GPU or bucket."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from atlas.evolution.plan import FAMILIES, run_ids
from atlas.spec import digest, read, save
from cloud import performance as perf
from cloud import suite_review


def stamp(offset):
    return (
        datetime(2026, 12, 16, 12, tzinfo=UTC) + timedelta(seconds=offset)
    ).isoformat()


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(perf, "BASE", tmp_path)
    return dict(
        variants=[], trials=[], audit=dict(rounds=0, trials=0, evaluation_requests={})
    ), []


def _calibrate(monkeypatch):
    def cases(duration):
        return [
            dict(
                id=str(n),
                preliminary=dict(request_sha256=digest(n), elapsed_sec=duration),
                record=dict(elapsed_sec=duration),
            )
            for n in range(6)
        ]

    cpu = dict(fixtures=cases(15))
    monkeypatch.setattr(suite_review, "check_record", lambda: (cpu, {"approved": True}))
    monkeypatch.setattr(suite_review, "confirm", lambda doc: {"approved": True})
    hardware = dict(
        source="gpu-test",
        at=stamp(7100),
        fixtures=cases(2.5),
        baseline_sha256=digest(cpu),
        reasoning_budget=2048,
        slots=6,
        weight_sha256=perf.WEIGHTS_SHA,
        weight_revision=perf.WEIGHTS_REV,
        gpu=dict(nvidia_smi="test GPU, 24", offload="offloaded 48/48 layers to GPU"),
        timing=dict(parallel_gpu_wall_seconds=12),
    )
    key = digest(hardware)
    save(perf.BASE / "hardware" / (key + ".json"), hardware)
    return key


def _review(eid, start, key):
    draft, final = digest([eid, 0]), digest([eid, 1])
    for i, sha in enumerate((draft, final)):
        rec = dict(
            protocol=perf.PROTOCOL if i == 0 else perf.FINAL_PROTOCOL,
            reviewer=perf.REVIEWER,
            request_sha256=sha,
            draft_sha256=draft if i else None,
            verdict={"verdict": "PASS"},
            elapsed_sec=2 if key else 6,
            weight_sha256=perf.WEIGHTS_SHA,
            weight_revision=perf.WEIGHTS_REV,
        )
        if key:
            rec.update(
                gpu_calibration_sha256=key,
                started_at=stamp(start + 2 + 3 * i),
                completed_at=stamp(start + 4 + 3 * i),
            )
        save(perf.BASE / "reviews" / eid / (sha + ".json"), rec)


def _round(study, n, start, end, key=None, mixed=False, limit=36):
    data, usage = study
    job_start = start + 100 if mixed else start + 1
    builds = []
    for i, eid in enumerate(
        f"{family}--ts-{'a' * (n - 1) + b}" for family in FAMILIES for b in "ab"
    ):
        gpu = key if i or not mixed else None
        begin = job_start + 1 if gpu else start + 1
        data["variants"].append(dict(id=eid, bundle_sha256=digest(eid)))
        receipt = dict(
            id=eid,
            created_at=stamp(begin + 20),
            gate=dict(all_controls_passed=True, bundle_sha256=digest(eid)),
        )
        save(perf.BASE / "receipts" / (eid + ".json"), receipt)
        if n > 1:
            _review(eid, begin, gpu)
        if gpu:
            builds.append(
                dict(task=eid, started=stamp(begin), finished=stamp(begin + 22), code=0)
            )
        for index, rid in enumerate(run_ids(eid)):
            if i * 6 + index >= limit:
                continue
            finish = start + 80 if mixed and not i else end
            trial = dict(
                id=rid,
                reward=0,
                status="done",
                env=eid,
                started_at=stamp(finish - 30),
                completed_at=stamp(finish),
                elapsed_s=30,
                attempt=1,
            )
            save(perf.BASE / "runs" / rid / "record.json", trial)
            data["trials"].append(dict(id=rid, reward=0))
            usage.append(
                dict(
                    run=rid,
                    status="200",
                    ts=stamp(finish - 20),
                    finish=stamp(finish - 18),
                )
            )
    if key:
        job = dict(
            round=n,
            started=stamp(job_start),
            finished=stamp(end + 3),
            admissions=builds,
            calibration=key,
            source="gpu-test",
            samples=[dict(reviewers=len(builds))],
            peak_reviewers=len(builds),
        )
        save(perf.BASE / "performance" / (digest(job) + ".json"), job)
    data["audit"].update(
        trials=len(data["trials"]),
        rounds=n if limit == 36 else n - 1,
        evaluation_requests={"200": len(usage)},
    )


def test_handover_is_separate_from_fully_parallel(study, monkeypatch):
    key = _calibrate(monkeypatch)
    _round(study, 1, 0, 3600)
    _round(study, 2, 3600, 7200)
    _round(study, 3, 7200, 9000, key, mixed=True)
    _round(study, 4, 9000, 9600, key)
    info = perf.derive_performance(*study)
    json.dumps(info, allow_nan=False)
    initial, base, mixed, parallel = info["rounds"]
    assert initial["grades_per_hour"] is None
    assert (base["grades_per_hour"], base["admissions_per_hour"]) == (36, 6)
    assert (
        mixed["mode"] == "mixed"
        and mixed["gpu_admissions"] == 5
        and mixed["parallel_grades"] == 30
    )
    assert mixed["peak_reviewers"] == 5 and mixed["peak_graded_sessions"] == 30
    assert parallel["wall_s"] == 600 and parallel["peak_graded_sessions"] == 36
    assert info["parallel_complete"]["rounds"] == [4]
    assert info["parallel_complete"]["speedup_vs_r2"] == 6
    assert info["post_round_2"]["speedup_vs_r2"] == 3
    assert info["calibration"][0]["batch_ratio"] == 15
    assert info["reviews"] == {
        "cpu_round_2": {"pairs": 6, "median_s": 12},
        "gpu": {"pairs": 11, "median_s": 4},
    }
    report = perf.describe_performance(info)
    assert "3.00×" in report and "6.00×" in report and "15.00×" in report


def test_partial_or_undated_round_has_no_rate(study):
    _round(study, 1, 0, 3600)
    _round(study, 2, 3600, 7200, limit=18)
    data, usage = study
    path = perf.BASE / "runs" / data["trials"][0]["id"] / "record.json"
    old = read(path)
    old.pop("started_at")
    save(path, old)
    info = perf.derive_performance(data, usage)
    assert info["cpu_round_2"]["wall_s"] is None and not info["post_round_2"]["rounds"]
    assert not info["calibration"] and "Partial (18/36)" in perf.describe_performance(
        info
    )


def test_interrupted_and_missing_records(study):
    _round(study, 1, 0, 3600)
    data, usage = study
    rid = data["trials"][0]["id"]
    folder = perf.BASE / "runs" / rid
    save(folder / "record.json", dict(read(folder / "record.json"), attempt=3))
    save(
        folder / "attempt-1/record.json",
        dict(
            id=rid,
            attempt=1,
            status="failed",
            reason="TimeoutExpired",
            requests=0,
            cost_usd=0,
            reserved_usd=0,
        ),
    )
    usage.extend([dict(run=rid, status="429"), dict(run=rid, status="transport_error")])
    data["audit"]["evaluation_requests"].update({"429": 1, "transport_error": 1})
    info = perf.derive_performance(data, usage)
    assert (
        info["attempts"]["recorded"] == 37
        and info["attempts"]["confirmed_infrastructure"] == 1
    )
    assert info["attempts"]["missing_prior_records"] == 1
    assert info["provider"]["fraction_429"] == round(1 / 38, 6)
    assert info["provider"]["median_success_seconds"] == 2
    assert perf._peak([(1, 2), (2, 3), (3, 4)]) == 1


def test_provider_groups_keep_forbidden_and_throttled_requests_separate():
    rows = [{"status": x} for x in ["403", "429", "429", "500", "503", "transport_error"]]
    result = perf._provider(rows)
    assert result["http_403"] == result["transport_errors"] == 1
    assert result["http_429"] == result["http_5xx"] == 2
    assert result["requests"] == 6 and result["fraction_429"] == round(2 / 6, 6)


def test_corrupt_or_unbound_receipts(study, monkeypatch):
    key = _calibrate(monkeypatch)
    _round(study, 1, 0, 3600)
    _round(study, 2, 3600, 7200)
    _round(study, 3, 7200, 8100, key)
    eid = "queue--ts-aaa"
    path = perf.BASE / "reviews" / eid / (digest([eid, 0]) + ".json")
    save(path, dict(read(path), gpu_calibration_sha256="other"))
    info = perf.derive_performance(*study)
    assert info["rounds"][-1]["mode"] == "mixed"
    hardware = perf.BASE / "hardware" / (key + ".json")
    save(hardware, dict(read(hardware), slots=1))
    with pytest.raises(AssertionError):
        perf.derive_performance(*study)
