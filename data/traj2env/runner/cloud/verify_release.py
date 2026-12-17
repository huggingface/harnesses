"""Read back one *complete* release. Run with RELEASE_SHA, /out read-only
and the two Python environments from release.sh. No Docker or model calls.
"""

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from copy import deepcopy
from math import isclose
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi
from tasksmith.gate import compute_spec_test_sha256, compute_workspace_manifest_sha256

from atlas.evolution import plan
from atlas.evolution.judge_model import PROTOCOL, REVIEWER, WEIGHTS_REV, WEIGHTS_SHA
from atlas.evolution.presentation import GET, VIEW
from atlas.evolution.review import FINAL_PROTOCOL
from atlas.evolution.runtime import check_receipt, names, starter
from atlas.exports import tool_stats
from atlas.recover import exact_files
from atlas.spec import BUDGET_USD, CELLS, HARNESSES, SPACE, digest, read
from cloud import release
from cloud.analysis import derive
from cloud.gpu_server import ARCHIVES
from cloud.gpu_validate import GPU_PROFILE, timings
from cloud.performance import _provider
from cloud.limit_analysis import derive_limit_analysis
from cloud.release import (
    BASE_COMMIT, BASE_DIGEST, ENTRY, RELEASES, SLUG, check_portable, csv_rows,
    download, hashes,
)
from cloud.replay_receipt import confirmed
from cloud.suite_review import confirm
from cloud.summary import aggregate
from cloud.ui import integrate, render

CALIBRATION = Path("/out/calibration/gpu")
FIRST_H200_SOURCE = "3aa6b0cd93df0f9d0114d5d1f5c0050d73fa86a1"

PRIOR = "41e62b2cb11af9736ac42badfe5241dd60ebf0fc"


def sums(files):
    return "".join(digest(files[k]) + "  " + k + "\n" for k in sorted(files)).encode()


def unpack(raw, manifest=True):
    files = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for item in archive.infolist():
            name = item.filename
            p = PurePosixPath(name)
            assert p.parts and not p.is_absolute() and ".." not in p.parts
            assert str(p) == name and name not in files
            assert item.external_attr >> 16 == (0o100755 if name.endswith(".sh") else 0o100644)
            files[name] = archive.read(item)
    if manifest:
        assert files.pop("SHA256SUMS") == sums(files)
    return files


def published(rev):
    assert re.fullmatch("[a-f0-9]{40}", rev)
    api = HfApi()
    space = api.space_info(SPACE, revision=rev)
    assert space.private and space.sdk == "static" and space.sha == rev
    receipt = read(RELEASES / (rev + ".json"))
    assert receipt["commit"] == rev and receipt["complete_export"]
    raw = download(rev, SLUG + "evidence.zip")
    assert digest(raw) == receipt["hashes"][SLUG + "evidence.zip"]
    archive = unpack(raw)
    original = archive.pop("atlas.html")
    assert digest(original) == BASE_DIGEST and download(rev, "atlas.html") == original
    offline = archive.pop(ENTRY)
    files, scored = {}, defaultdict(dict)
    for name, value in archive.items():
        if name.startswith(SLUG):
            files[name[len(SLUG):]] = value
        else:
            folder, eid, path = name.split("/", 2)
            assert folder == "scored"
            plan.parse(eid)
            scored[eid][path] = value
    files["evidence.zip"] = raw
    files["dashboard.zip"] = download(rev, SLUG + "dashboard.zip")
    files["SHA256SUMS"] = sums(files)
    front = {name: download(rev, name) for name in (ENTRY, "index.html")}
    assert unpack(files["dashboard.zip"]) == {ENTRY: front[ENTRY], "atlas.html": original}
    full = {SLUG + name: raw for name, raw in files.items()} | front
    assert hashes(full) == receipt["hashes"]
    # One metadata lookup per batch of published paths, never a repository walk.
    paths = sorted(full)
    for i in range(0, len(paths), 100):
        batch = paths[i:i + 100]
        items = api.get_paths_info(SPACE, paths=batch, repo_type="space", revision=rev)
        assert sorted(item.path for item in items) == batch
        for item in items:
            value = full[item.path]
            assert item.size == len(value)
            if item.lfs:
                assert item.lfs.sha256 == digest(value)
            else:
                blob = b"blob " + str(len(value)).encode() + b"\0" + value
                assert item.blob_id == hashlib.sha1(blob).hexdigest(), item.path
    prior = read(RELEASES / (PRIOR + ".json"))
    assert prior["commit"] == PRIOR and prior["complete_export"] and prior["grades"] == 54
    for name, sha in prior["hashes"].items():
        if name.startswith(tuple(SLUG + p + "/" for p in ("bundles", "controls", "traces", "checks", "verdicts"))):
            assert receipt["hashes"][name] == sha, name
    data = json.loads(files["snapshot.json"])
    assert data["checkpoint"] == receipt["checkpoint"]
    assert data["audit"]["trials"] == receipt["grades"] == len(data["trials"])
    print("Verified", len(paths), "Space files and original dashboard at", rev)
    return data, files, scored, (original, front, offline)


def check_history(rev):
    """Compare every completed release's per-task and per-trial hashes."""
    receipt = read(RELEASES / (rev + ".json"))
    assert receipt["commit"] == rev and receipt["complete_export"]
    prefixes = tuple(
        SLUG + folder + "/" for folder in ("traces", "checks", "verdicts", "bundles", "controls")
    )
    verified, snapshots = set(), []
    for path in RELEASES.glob("*.json"):
        if path.stem == rev or not re.fullmatch("[0-9a-f]{40}", path.stem):
            continue
        old = read(path)
        assert old["commit"] == path.stem
        if not old["complete_export"] or old["grades"] > receipt["grades"]:
            continue
        for name, sha in old["hashes"].items():
            if name.startswith(prefixes):
                assert receipt["hashes"].get(name) == sha, (path.stem, name)
                verified.add(name)
        snapshots.append(old["grades"])
    print("Compared", len(verified), "immutable files with", len(snapshots),
          "other completed releases at", sorted(set(snapshots)), "grades")
    return len(verified)


def registry(images):
    # The controller uses openenv-core. Read OCI layers using the pinned builder.
    subprocess.run(["/tmp/images/bin/python", "-c", """
import json, sys
from portable import CONFIG, IMAGE, OCIRegistryClient, _verify_all, private, version
if not __debug__ or version("openenv") != "1.0.0":
    raise RuntimeError("Need OpenEnv 1.0.0 with assertions enabled")
images = json.load(sys.stdin)
private()
with OCIRegistryClient(credential_registry="cr.hf.co", timeout=180) as client:
    desc, manifest, config = client.resolve_linux_amd64(IMAGE)
    assert desc.config["digest"] == CONFIG
    pins = {k: (v["image"], v["files"]) for k, v in images.items()}
    assert _verify_all(client, manifest, config, pins) == images
"""], cwd=Path(__file__).parent, input=json.dumps(images), text=True, check=True)


def verdict(v, keys):
    assert v["test_names"] == keys and v["total_tests"] == len(keys)
    assert v["image_config"] == plan.VM_CONFIG
    failed = set(v["failures"])
    assert failed <= set(keys) and v["failed_tests"] == len(failed) == len(v["failures"])
    if v["evaluation_status"] == "graded":
        assert v["executed_tests"] == len(keys) == v["passed_tests"] + len(failed)
        assert v["reward"] == int(not failed)
    else:
        assert v["evaluation_status"] == "invalid_submission" and not failed
        assert v["reward"] == v["executed_tests"] == v["passed_tests"] == 0


def grade(t, desc, keys, files):
    rid, eid, cell = t["id"], t["variant"], t["cell"]
    assert rid == eid + "--by--" + cell
    for k in ("trace", "checks", "verdict"):
        folder = k if k == "checks" else k + "s"
        assert t[k + "_url"] == VIEW + folder + "/" + rid + ".json"
    trace, checks, v = (json.loads(files[f"{k}/{rid}.json"]) for k in ("traces", "checks", "verdicts"))
    verdict(v, keys)
    assert v["environment"] == eid and v["starter_sha256"] == desc.fingerprint
    assert (t["reward"], t["verifier_status"], t["tests_passed"], t["tests_total"]) == (
        v["reward"], v["evaluation_status"], v["passed_tests"], len(keys))
    assert digest(trace) == t["trace_sha256"] and desc.instruction() == trace["steps"][0]["message"]
    agent = trace["agent"]
    assert (agent["name"], agent["model_name"]) == CELLS[cell] == (t["harness"], t["model"])
    assert agent["version"] == HARNESSES[t["harness"]]
    final = trace["steps"][-1]["extra"]
    assert final["origin"] == "submission_check" and final["exit_code"] == checks[-1]["status"]
    assert checks[0]["status"] != 0 and checks[0]["sha256"] == digest(desc.files)
    assert checks[-1]["sha256"] == v["project_sha256"] == digest(exact_files(trace, desc))
    assert t["public_checks_pass"] == int(final["exit_code"] == 0)
    assert all(t[k] == value for k, value in tool_stats(trace).items())
    assert 0 < t["attempt_requests"] <= 48
    stages = {i: [] for i in range(t["round"] + 1)}
    for key in keys:
        match = re.match(r"test_s(\d+)_", key)
        stages[int(match[1]) if match else 0].append(
            v["evaluation_status"] == "graded" and key not in v["failures"])
    assert all(stages.values())
    assert t["first_failed_stage"] == next((i for i in stages if not all(stages[i])), None)
    assert t["original_pass"] == all(stages[0]) and t["newest_stage_pass"] == all(stages[t["round"]])
    return trace["session_id"]


def task(row, original, image, files, combined):
    eid, pin = row["id"], image["image"]
    assert pin == row["image"]
    assert row["download"] == GET + f"bundles/{eid}.zip"
    assert row["controls_url"] == VIEW + f"controls/{eid}.json"
    assert image["files"] == {"workspace/" + k.removeprefix("environment/"): digest(v) for k, v in original.items() if k.startswith("environment/")}
    bundle = files[f"bundles/{eid}.zip"]
    config = original["task.toml"]
    assert config.count(plan.IMAGE.encode()) == 1
    portable = original | {"task.toml": config.replace(plan.IMAGE.encode(), pin.encode())}
    assert unpack(bundle, False) == portable
    for k, value in portable.items():
        assert combined.pop(eid + "/" + k) == value
    check_portable(eid, bundle, pin, original["instruction.md"].decode())
    record = json.loads(files[f"controls/{eid}.json"])
    assert record["id"] == eid and record["tasksmith_revision"] == plan.TS_REV
    assert record["family"] == row["family"] and record["history"] == row["lineage"]
    assert record["parent"] == row["parent"] and record["round"] == row["round"]
    assert record["metadata"]["operator"] == row["operator"]
    gate = record["gate"]
    assert gate["bundle_sha256"] == row["bundle_sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / eid
        for name, content in original.items():
            dest = path / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            dest.chmod(0o755 if name.endswith(".sh") else 0o644)
        check_receipt(path, record)
        assert gate["spec_test_sha256"] == compute_spec_test_sha256(path)
        assert gate["workspace_manifest_sha256"] == compute_workspace_manifest_sha256(path / "environment")
        desc, keys = starter(path), names(path)
    assert desc.fingerprint == row["fingerprint"] and len(keys) == record["tests"] == row["checks"]
    assert len(record["details"]) == row["controls_passed"] == 5
    for v in record["details"].values():
        assert v["evaluation_status"] == "graded"
        verdict(v, keys)
    return desc, keys


def rounds(data, files, scored, images):
    a = data["audit"]
    rows = {r["id"]: r for r in data["trials"]}
    variants = {v["id"]: v for v in data["variants"]}
    assert len(variants) == len(data["variants"]) == a["distinct_tasks"] == a["blind_reviews_accepted"] == 36
    assert len({v["fingerprint"] for v in variants.values()}) == len({img["image"] for img in images.values()}) == 36
    assert set(variants) == set(images) == set(scored) and sorted(variants) == sorted(a["eligible_ids"])
    for folder in ("traces", "checks", "verdicts", "controls", "bundles"):
        nameset = variants if folder in ("controls", "bundles") else rows
        ext = "zip" if folder == "bundles" else "json"
        assert {k for k in files if k.startswith(folder + "/")} == {f"{folder}/{k}.{ext}" for k in nameset}
    assert sorted(rows) == a["graded_ids"] and len(rows) == len(data["trials"]) == a["trials"] == 216
    assert a["complete"] is True and a["controls"] == 180
    assert a["rounds"] == len(data["rounds"]) == plan.ROUNDS == 6
    sessions, history = set(), dict.fromkeys(plan.FAMILIES, "")
    combined = unpack(files["tasks.zip"])
    for n in range(1, 7):
        result = data["rounds"][str(n)]
        scores = []
        for family in plan.FAMILIES:
            for choice in plan.CHOICES:
                path = history[family] + choice
                eid = plan.child(family, path)
                v = variants[eid]
                desc, keys = task(v, scored[eid], images[eid], files, combined)
                trials = [rows[rid] for rid in plan.run_ids(eid)]
                for r in [v, *trials]:
                    assert (r["family"], r["lineage"], r["parent"], r["round"]) == (family, path, plan.parent(eid), n)
                for t in trials:
                    assert t["variant"] == eid and v[t["cell"]] == t["reward"]
                    sessions.add(grade(t, desc, keys, files))
                rewards = {t["cell"]: t["reward"] for t in trials}
                assert len(trials) == v["trials"] == 6 and v["passed"] == sum(rewards.values())
                assert v["tests_passed"] == sum(t["tests_passed"] for t in trials)
                assert v["tests_total"] == len(keys) * 6
                assert v["cost_usd"] == round(sum(t["cost_usd"] for t in trials), 10)
                scores.append(dict(id=eid, parent=plan.parent(eid), passed=v["passed"], trials=6,
                                   cell_rewards=rewards, checks_passed=v["tests_passed"],
                                   checks_total=v["tests_total"], usd=v["cost_usd"]))
        assert result["round"] == n and result["scores"] == scores
        for family in plan.FAMILIES:
            pair = [s for s in scores if plan.parse(s["id"])[0] == family]
            winner = min(pair, key=plan.score_key)["id"]
            assert result["selected"][family] == winner
            assert all(variants[s["id"]]["selected"] == (s["id"] == winner) for s in pair)
            history[family] = plan.parse(winner)[1]
        print("Verified round", n, "36 grades, 30 controls and 3 selections")
    assert not combined and len(sessions) == a["unique_sessions"] == a["atif_scans"] == 216
    assert a["attempts"] == sum(t["attempt"] for t in rows.values())
    assert a["terminations"] == Counter(t["termination"] for t in rows.values())
    assert a["passed"] == sum(t["reward"] for t in rows.values())


def records(raw):
    return list(csv.DictReader(io.StringIO(raw.decode())))


def accounting(data, files):
    audit, compute = data["audit"], data["compute"]
    usage, calls = records(files["usage.csv"]), defaultdict(list)
    assert Counter(u["status"] for u in usage) == audit["evaluation_requests"]
    assert "inflight" not in audit["evaluation_requests"]
    assert _provider(usage) == data["performance"]["provider"]
    assert derive_limit_analysis(data, usage) == data["limit_analysis"] == json.loads(files["response-lengths.json"])
    for u in usage:
        calls[u["run"]].append(u)
    for t in data["trials"]:
        group = calls.pop(t["id"])
        assert len(group) == t["requests"] and all(u["model"] == t["model"] for u in group)
        assert isclose(sum(float(u["usd"]) for u in group), t["cost_usd"], abs_tol=1e-10)
        for k in ("prompt", "completion"):
            assert sum(int(u[k] or 0) for u in group) == t[k + "_tokens"]
    assert not calls and isclose(sum(float(u["usd"]) for u in usage), audit["evaluation_cost_usd"], abs_tol=1e-8)
    ledger = audit["combined_ledger"]
    assert ledger["spent_usd"] >= audit["evaluation_cost_usd"]
    assert ledger["reserved_usd"] + 1e-8 >= sum(float(u["reserved"]) for u in usage)
    assert audit["interrupted_batch_allowance_usd"] == json.loads(files["recovery.json"])["allowance_usd"] == 32.34
    assert audit["jobs_budget_usd"] == 50
    assert ledger["spent_usd"] + ledger["reserved_usd"] + 32.34 + 50 <= BUDGET_USD == audit["cost_ceiling_usd"]
    key = compute["sha256"]
    assert re.fullmatch("[0-9a-f]{64}", key)
    raw = Path("/out/compute", key + ".json").read_bytes()
    assert digest(raw) == key
    charges = json.loads(raw)
    jobs = charges.pop("records")
    assert charges | {"sha256": key} == compute and csv_rows(jobs) == files["jobs.csv"]
    assert len({j["id"] for j in jobs}) == len(jobs)
    assert all(abs(j["usd_estimate"] - j["seconds"] * j["usd_hour"] / 3600) < 1e-7 for j in jobs)
    assert abs(sum(j["usd_estimate"] for j in jobs) - compute["estimate_usd"]) < 1e-5
    assert 0 <= compute["estimate_usd"] <= 50


def inputs(record):
    return {r["id"]: r["preliminary"]["request_sha256"] for r in record["fixtures"]}


def hardware(doc, suite):
    """Check the private GPU calibration, including the first H200 schema."""
    assert re.fullmatch("[a-f0-9]{40}", doc["source"])
    assert doc["baseline_sha256"] == digest(suite["evidence"])
    assert doc["weight_revision"] == WEIGHTS_REV and doc["weight_sha256"] == WEIGHTS_SHA
    assert (doc["slots"], doc["context_per_slot"], doc["reasoning_budget"]) == (6, 65536, 2048)
    assert doc["cuda_assets"] == ARCHIVES
    # This production revision used the same defaults before recording them.
    if doc["source"] != FIRST_H200_SOURCE or "gpu_profile" in doc:
        assert doc.get("gpu_profile") == GPU_PROFILE
    offload = re.fullmatch(r"offloaded (\d+)/(\d+) layers to GPU", doc["gpu"]["offload"])
    assert offload and 0 < int(offload[1]) == int(offload[2])
    peak = doc["peak_active_requests"]
    assert peak is None or (type(peak) is int and 1 <= peak <= 6)
    assert read(CALIBRATION / (digest(doc) + ".json")) == doc

    assert inputs(doc) == inputs(suite["evidence"])
    assert confirm(doc) == suite["checks"]
    assert doc["timing"]["cpu_fixture_seconds"] == timings(suite["evidence"])
    assert doc["timing"]["gpu_fixture_seconds"] == timings(doc)


def check_timing_index(performance, files):
    expected = {}
    for row in performance["rounds"]:
        for key in row["jobs"]:
            assert re.fullmatch("[0-9a-f]{64}", key) and key not in expected
            expected[key] = row["round"]
    actual = {}
    for path, raw in files.items():
        if path.startswith("performance/"):
            doc = json.loads(raw)
            key = digest(doc)
            assert path == f"performance/{key}.json"
            actual[key] = doc["round"]
    assert actual == expected, "Performance receipt coverage differs from the round index"
    assert {f"hardware/{c['sha256']}.json" for c in performance["calibration"]} == {
        name for name in files if name.startswith("hardware/")
    }


def check_study(data):
    # Reconstruct classifications without overwriting the fields under audit.
    replica = deepcopy(data)
    assert derive(replica) == data["study"]
    assert replica["trials"] == data["trials"], "Published trial classification differs"


def reviews(data, files):
    check_timing_index(data["performance"], files)
    for name, (evidence, checks) in {
        "calibration": release.check_record(),
        "reviewer-check-v3": release.coder_check(earlier=True),
        "reviewer-check": release.coder_check(),
        "reasoner-check": release.check_reasoner(),
        "suite-check": release.suite_check(),
    }.items():
        assert json.loads(files[name + ".json"]) == dict(evidence=evidence, checks=checks)
    assert release.telemetry_check() == json.loads(files["telemetry-probes.json"])
    suite = json.loads(files["suite-check.json"])
    assert digest(suite["evidence"]) == data["reviewer_check_sha256"]

    for path, raw in files.items():
        if path.startswith(("hardware/", "performance/")):
            doc = json.loads(raw)
            assert digest(doc) == PurePosixPath(path).stem
            if path.startswith("hardware/"):
                hardware(doc, suite)
            else:
                matched = json.loads(files[f"hardware/{doc['calibration']}.json"])
                assert doc["source"] == matched["source"]
    reviews = json.loads(files["reviews.json"])
    if "excluded-a100.json" in files:
        excluded = json.loads(files["excluded-a100.json"])
        pilot = excluded["evidence"]
        assert digest(pilot) == excluded["sha256"] == "bfc81ca44e9b49a64a7c178e7fb473a14e0e491cf737221d1419d3cd8b31f721"
        assert inputs(pilot) == inputs(suite["evidence"])
        assert [x["id"] for x in pilot["fixtures"] if x["observed"]["verdict"] != suite["checks"][x["id"]]] == excluded["disagreements"] == ["repair-42"]
        assert all(r.get("gpu_calibration_sha256") != excluded["sha256"] for r in reviews.values())
    for v in data["variants"]:
        eid = v["id"]
        passed = [r for r in reviews.values() if r["task"] == eid and r["status"] == "PASS"]
        assert passed, eid
        # The first five admissions predate the two-pass reviewer.
        if v["round"] == 1 and eid != "telemetry--ts-b":
            assert any(r["model"] == "Qwen/Qwen3-4B" and r["weight_sha256"] ==
                       "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5" for r in passed)
            continue
        finals = [r for r in passed if r["protocol"] == FINAL_PROTOCOL]
        assert finals, eid
        for r in finals:
            draft = reviews[r["draft_sha256"]]
            assert draft["protocol"] == PROTOCOL and draft["rechecked"] and draft["task"] == eid
            for record in (draft, r):
                assert record["model"] == REVIEWER and record["weight_revision"] == WEIGHTS_REV
                assert record["weight_sha256"] == WEIGHTS_SHA
                key = record.get("gpu_calibration_sha256")
                if key:
                    assert f"hardware/{key}.json" in files


def main():
    if not __debug__:
        raise RuntimeError("The release verifier requires Python assertions")
    rev = os.environ["RELEASE_SHA"]
    data, files, scored, (original, front, offline) = published(rev)
    check_history(rev)
    audit, base = data["audit"], data["baseline"]
    assert audit["baseline_commit"] == base["baseline_commit"] == BASE_COMMIT
    assert audit["tasksmith_revision"] == base["tasksmith_revision"] == plan.TS_REV
    raw = download(rev, "atlas/evaluation.csv")
    assert raw == download(BASE_COMMIT, "atlas/evaluation.csv") and digest(raw) == base["source_sha256"]
    ranked = plan.rank_starters(records(raw))
    assert ranked == base["ranked"] and len(ranked) == 9
    assert (sum(x["trials"] for x in ranked), sum(x["passed"] for x in ranked)) == (294, 263)
    assert [r["seed"] for r in ranked[:3]] == list(plan.FAMILIES)
    assert base["selected"] == [s + "--original" for s in plan.FAMILIES]
    assert json.loads(files["selection.json"]) == {"baseline": base, "rounds": data["rounds"]}
    assert json.loads(files["audit.json"]) == audit and json.loads(files["performance.json"]) == data["performance"]
    images = json.loads(files["images.json"])
    rounds(data, files, scored, images)
    replays = confirmed(files, images, RELEASES, SLUG)
    assert replays == json.loads(files["image-replays.json"]) and replays.keys() == images.keys()
    assert data["image_replays"] == dict(images=36, trials=216, controls=180)
    assert "excluded-a100.json" in files
    reviews(data, files)
    accounting(data, files)
    check_study(data)
    assert aggregate(data)["n"] == 6
    assert len(data["scores"]) == 49
    for s in data["scores"]:
        group = [t for t in data["trials"] if s["round"] in ("all", t["round"]) and s["cell"] in ("all", t["cell"])]
        assert s["trials"] == len(group) and s["passed"] == sum(t["reward"] for t in group)
        assert s["pass_rate"] == round(s["passed"] / len(group), 6)
        assert s["usd"] == round(sum(t["cost_usd"] for t in group), 10)
    tables = dict(data["study"], variants=data["variants"], evaluations=data["trials"], scores=data["scores"])
    for name, rows in tables.items():
        assert csv_rows(rows) == files[name + ".csv"], name
    dashboard, body = render(data)
    assert dashboard == front[ENTRY] and front["index.html"] == integrate(original, body)
    assert offline == render(data, offline=True)[0]
    registry(images)
    print("Verified", rev, "36 private images, 216 replayed grades, 180 replayed controls,",
          audit["passed"], "passes, evaluation USD", audit["evaluation_cost_usd"],
          "Jobs estimate USD", data["compute"]["estimate_usd"])


if __name__ == "__main__":
    main()
