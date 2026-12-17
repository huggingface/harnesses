"""Check reviewer evidence, archive history and derived results offline."""

from copy import deepcopy

import pytest

from atlas.spec import digest, save
from cloud import verify_release as verify
from cloud.test_judge_check import record


@pytest.mark.parametrize("kind", ["traces", "checks", "verdicts", "bundles", "controls"])
def test_check_history(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(verify, "RELEASES", tmp_path)
    name = verify.SLUG + kind + "/file"
    old, latest = "a" * 40, "b" * 40
    for rev in (old, latest):
        save(tmp_path / (rev + ".json"), {
            "commit": rev, "complete_export": True, "grades": 216,
            "hashes": {name: "c" * 64, "index.html": rev},
        })
    assert verify.check_history(latest) == 1
    save(tmp_path / (old + ".json"), {
        "commit": old, "complete_export": True, "grades": 210, "hashes": {name: "d" * 64},
    })
    with pytest.raises(AssertionError):
        verify.check_history(latest)


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "CALIBRATION", tmp_path)
    cases = record()["fixtures"]
    reject, accept = deepcopy(cases[:2])
    reject["id"], accept["id"] = "repair-81", "repair-42"
    reject["observed"].update(fn_issues=[], fp_issues=["Only even inputs tested. Odd inputs never checked."])
    cases.extend([reject, accept])
    for row in cases:
        key = digest(row["id"])
        row["preliminary"] = dict(row["record"], request_sha256=key, elapsed_sec=1)
        row["record"].update(protocol=verify.FINAL_PROTOCOL, draft_sha256=key, elapsed_sec=2)
    cpu = {"fixtures": cases}
    suite = dict(evidence=cpu, checks=verify.confirm(cpu))
    doc = dict(
        source="c" * 40, baseline_sha256=digest(cpu), slots=6, reasoning_budget=2048,
        weight_sha256=verify.WEIGHTS_SHA, weight_revision=verify.WEIGHTS_REV,
        context_per_slot=65536, cuda_assets=verify.ARCHIVES, gpu_profile=verify.GPU_PROFILE,
        gpu={"offload": "offloaded 41/41 layers to GPU"}, peak_active_requests=6,
        fixtures=deepcopy(cases),
        timing=dict(cpu_fixture_seconds=verify.timings(cpu), gpu_fixture_seconds=verify.timings(cpu)),
    )
    return doc, suite


@pytest.mark.parametrize("legacy", [True, False])
def test_matched_profiles(calibration, legacy):
    doc, suite = calibration
    if legacy:
        doc["source"] = verify.FIRST_H200_SOURCE
        del doc["gpu_profile"]
    save(verify.CALIBRATION / (digest(doc) + ".json"), doc)
    verify.hardware(doc, suite)


@pytest.mark.parametrize("defect", ["omitted", "altered", "offload", "budget", "input", "verdict", "timing", "receipt"])
def test_profile_corruption(calibration, defect):
    doc, suite = calibration
    if defect == "omitted":
        del doc["gpu_profile"]
    elif defect == "altered":
        doc["source"] = verify.FIRST_H200_SOURCE
        doc["gpu_profile"] = {**doc["gpu_profile"], "flash_attention": "off"}
    elif defect == "offload":
        doc["gpu"]["offload"] = "offloaded 40/41 layers to GPU"
    elif defect == "budget":
        doc["reasoning_budget"] //= 2
    elif defect == "input":
        doc["fixtures"][0]["preliminary"]["request_sha256"] = "f" * 64
        doc["fixtures"][0]["record"]["draft_sha256"] = "f" * 64
    elif defect == "verdict":
        doc["fixtures"][-1]["observed"]["verdict"] = "FAIL"
    elif defect == "timing":
        doc["timing"]["gpu_fixture_seconds"]["repair-42"] += 1
    save(verify.CALIBRATION / (digest(doc) + ".json"), {} if defect == "receipt" else doc)
    with pytest.raises(AssertionError):
        verify.hardware(doc, suite)


def test_performance_index_covers_each_receipt_once():
    doc = {"round": 4}
    key = digest(doc)
    path = f"performance/{key}.json"
    files = {path: b'{"round":4}'}
    index = dict(rounds=[dict(round=4, jobs=[key])], calibration=[])
    verify.check_timing_index(index, files)
    with pytest.raises(AssertionError):
        verify.check_timing_index(index, {})
    for row in (dict(round=4, jobs=[]), dict(round=5, jobs=[key]), dict(round=4, jobs=[key, key])):
        with pytest.raises(AssertionError):
            verify.check_timing_index(dict(index, rounds=[row]), files)
    with pytest.raises(AssertionError):
        verify.check_timing_index(dict(index, calibration=[{"sha256": key}]), files)


def test_verification_never_corrects_a_published_classification(monkeypatch):
    def derive(data):
        data["trials"][0]["first_miss_class"] = "original"
        return {"diagnostics": []}

    monkeypatch.setattr(verify, "derive", derive)
    data = {"trials": [{"first_miss_class": "newest_only"}], "study": {"diagnostics": []}}
    with pytest.raises(AssertionError, match="classification"):
        verify.check_study(data)
    assert data["trials"][0]["first_miss_class"] == "newest_only"
    data["trials"][0]["first_miss_class"] = "original"
    verify.check_study(data)
