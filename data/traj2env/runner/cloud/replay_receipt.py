"""Tie each offline image execution to the exact public and private release bytes."""

import json
from pathlib import Path

from atlas.evolution.plan import run_ids
from atlas.spec import digest, read, save

ARTIFACTS = Path("/out/qualified")
PROBES = {
    "noop": None,
    "oracle": "solution/solve.sh",
    "replay": "solution/solve.sh",
    "known_wrong_probe": "probes/known_wrong.sh",
    "valid_alt_probe": "probes/valid_alternative.sh",
}
KEYS = (
    "evaluation_status",
    "passed_tests",
    "failed_tests",
    "total_tests",
    "executed_tests",
    "reward",
    "test_names",
    "failures",
)


def signature(row):
    return {k: sorted(row[k]) if k == "failures" else row[k] for k in KEYS}


def check_record(rec, eid, binding, expected):
    assert rec["task"] == eid and rec["binding"] == binding
    assert len(rec["observed"]) == len(expected) == 11
    assert rec["observed"] == expected
    assert rec["source"] and rec["space_revision"]
    assert rec["offline"] and rec["separate_verifier"]


def binding_for(file, eid, image, bundle, folder=None):
    control = json.loads(file(f"controls/{eid}.json"))
    assert control["id"] == eid and control["gate"]["all_controls_passed"]
    assert set(PROBES) == set(control["details"])
    expected = {k: signature(v) for k, v in control["details"].items()}
    trace_ids = {}
    for rid in run_ids(eid):
        trace = file(f"traces/{rid}.json")
        original = json.loads(file(f"verdicts/{rid}.json"))
        assert original["environment"] == eid
        expected[rid] = signature(original)
        trace_ids[rid] = {
            "trace_sha256": digest(trace),
            "final_sha256": original["project_sha256"],
        }
        if folder is not None:
            save(folder / (rid + ".json"), trace)
    binding = {
        "image": image["image"],
        "config": image["config"],
        "task_zip_sha256": digest(bundle),
        "control_sha256": digest(control),
        "submissions": trace_ids,
        "verdicts_sha256": digest(expected),
    }
    return binding, expected


def confirmed(files, images, releases, prefix):
    observed = {}
    for eid, image in images.items():
        name = f"bundles/{eid}.zip"
        binding, expected = binding_for(files.__getitem__, eid, image, files[name])
        ticket = ARTIFACTS / eid / (digest(binding) + ".json")
        if not ticket.exists():
            continue
        obj = read(ticket)
        check_record(obj, eid, binding, expected)
        commit = obj["space_revision"]
        source = read(releases / (commit + ".json"))
        assert source["complete_export"] and source["commit"] == commit
        for path in [
            name,
            f"controls/{eid}.json",
            *[
                f"{folder}/{rid}.json"
                for folder in ("traces", "verdicts")
                for rid in run_ids(eid)
            ],
        ]:
            assert source["hashes"][prefix + path] == digest(files[path])
        observed[eid] = obj
    return observed
