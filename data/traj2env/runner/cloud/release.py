"""Build one private release from the audited checkpoint and verified OCI layers."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from harbor.models.task.task import Task
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from atlas.evolution.plan import BASE, BUNDLES, IMAGE, RECORDS, TRIALS
from atlas.evolution.presentation import DIR, table
from atlas.exports import csv_file
from atlas.meter import transaction
from atlas.publish import check_bytes, encoded
from atlas.spec import ROOT, SPACE, digest, read
from cloud.analysis import brief, derive
from cloud.calibration import check_record
from cloud.performance import derive_performance, describe_performance
from cloud.limit_analysis import derive_limit_analysis, describe_limit_analysis
from cloud.judge_check import check_reasoner
from cloud.judge_check import check_record as coder_check
from cloud.replay_receipt import confirmed
from cloud.suite_review import check_record as suite_check
from cloud.speed_chart import render_speed_chart
from cloud.summary import render_figure
from cloud.telemetry_probes import check_record as telemetry_check
from cloud.ui import integrate, render

CLOUD = Path("/out")
BASE_COMMIT = "256fd561d96414044ff8dcdad95f583bcd9fc0d0"
BASE_DIGEST = "01a28505617f3a15cc199dcb3128e1058d9bf44a90fd8ce50e257e23e52f2c91"
RELEASES = CLOUD / "publications"
ENTRY = "evolution.html"
SOURCE = Path(__file__).parent
SLUG = DIR + "/"


def clean(path, data):
    p = PurePosixPath(path)
    assert not p.is_absolute() and ".." not in p.parts and str(p) == path
    assert isinstance(data, bytes)
    if not path.endswith(".zip"):
        try:
            check_bytes(data)
        except ValueError:
            raise ValueError(f"Possible credential in {path}") from None
        assert b"/Users/" not in data and b"/data/workspaces/" not in data
        assert b"/tmp/run/private/" not in data
    else:
        assert data[:2] == b"PK"
    return data


def package(files, manifest=False):
    items = dict(files)
    if manifest:
        items["SHA256SUMS"] = "".join(
            digest(items[k]) + "  " + k + "\n" for k in sorted(items)
        ).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in sorted(items.items()):
            entry = zipfile.ZipInfo(name, date_time=(2026, 12, 16, 0, 0, 0))
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            z.writestr(entry, clean(name, content), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
        assert not z.testzip() and sorted(z.namelist()) == sorted(items)
        assert all(z.read(path) == raw for path, raw in items.items())
    return buf.getvalue()


def download(revision, path):
    return Path(
        hf_hub_download(
            SPACE,
            path,
            repo_type="space",
            revision=revision,
            cache_dir=ROOT / "hub-cache",
        )
    ).read_bytes()


def contents(folder):
    files = {}
    for p in sorted(folder.rglob("*")):
        assert not p.is_symlink()
        if not p.is_file():
            continue
        rel = p.relative_to(folder).as_posix()
        assert p.stat().st_size <= 1024**2
        assert rel.split("/")[0] in {
            "task.toml",
            "instruction.md",
            "environment",
            "solution",
            "probes",
            "tests",
        }
        files[rel] = clean(rel, p.read_bytes())
    return files


def check_portable(eid, data, pin, original_instruction=None):
    # Check what Harbor resolves after unpacking the actual download. The
    # verifier must start with the published image and receive tests separately.
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp) / eid
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(workspace)
        assert Task.is_valid_dir(workspace)
        task = Task(workspace)
        cfg = task.config
        verifier = resolve_verifier_environment_definition(cfg, task.paths)
        assert verifier is not None and not verifier.bundled_tests
        assert cfg.environment.docker_image == verifier.config.docker_image == pin
        assert cfg.environment.workdir == verifier.config.workdir == "/workspace"
        assert all(
            obj.network_mode == "no-network"
            for obj in (cfg.environment, cfg.agent, cfg.verifier, verifier.config)
        )
        if original_instruction is None:
            original_instruction = Task(BUNDLES / eid).instruction
        assert task.instruction == original_instruction


def csv_rows(rows):
    assert rows
    return csv_file(list(rows[0]), rows)


def render_release(data, images, original):
    assert digest(original) == BASE_DIGEST
    assert data["audit"]["baseline_commit"] == BASE_COMMIT
    assert data["audit"]["atif_scans"] == len(data["trials"])
    assert data["audit"]["unique_sessions"] == len(data["trials"])
    assert data["checkpoint"]["sha256"] == os.environ["INPUT_SHA256"]
    assert data["audit"]["interrupted_batch_allowance_usd"] == 32.34
    assert set(images) == set(data["audit"]["eligible_ids"])
    files, originals, portable = {}, {}, {}

    def include(name, raw):
        assert name not in files
        files[name] = clean(name, raw)

    study = derive(data)
    for name, rows in study.items():
        if rows:
            include(name + ".csv", csv_rows(rows))
    data["study"] = study
    for row in data["variants"]:
        eid = row["id"]
        row["image"] = images[eid]["image"]
        scored = contents(BUNDLES / eid)
        assert {
            "workspace/" + k.removeprefix("environment/"): digest(v)
            for k, v in scored.items()
            if k.startswith("environment/")
        } == images[eid]["files"]
        config = scored["task.toml"]
        assert config.count(IMAGE.encode()) == 1
        copy = dict(scored)
        copy["task.toml"] = config.replace(IMAGE.encode(), row["image"].encode())
        assert (
            copy["task.toml"].replace(row["image"].encode(), IMAGE.encode()) == config
        )
        originals.update({"scored/" + eid + "/" + k: v for k, v in scored.items()})
        portable.update({eid + "/" + k: v for k, v in copy.items()})
        download_zip = package(copy)
        check_portable(eid, download_zip, row["image"])
        include("bundles/" + eid + ".zip", download_zip)
        control = read(RECORDS / (eid + ".json"))
        assert control["gate"]["bundle_sha256"] == row["bundle_sha256"]
        include("controls/" + eid + ".json", encoded(control))
    for row in data["trials"]:
        rid = row["id"]
        folder = TRIALS / rid
        meta = read(folder / "harness.json")
        row["attempt_requests"] = meta["proxy_requests"]
        row["verdict_url"] = row["trace_url"].replace("/traces/", "/verdicts/")
        row["checks_url"] = row["trace_url"].replace("/traces/", "/checks/")
        for name, source in (
            ("traces", "trajectory"),
            ("checks", "checks"),
            ("verdicts", "verifier"),
        ):
            include(
                name + "/" + rid + ".json", (folder / (source + ".json")).read_bytes()
            )
        assert digest(read(folder / "trajectory.json")) == row["trace_sha256"]
        assert read(folder / "verifier.json")["reward"] == row["reward"]
    receipts = confirmed(files, images, RELEASES, SLUG)
    if os.environ.get("REQUIRE_FULL_REPLAY") == "1":
        assert set(receipts) == set(images)
    data["image_replays"] = {
        "images": len(receipts),
        "trials": 6 * len(receipts),
        "controls": 5 * len(receipts),
    }
    include("image-replays.json", encoded(receipts))
    print("Portable replays confirmed", data["image_replays"])
    include("tasks.zip", package(portable, True))
    include("images.json", encoded(images))
    history = []
    for path in sorted((BASE / "rejections").glob("*/*.json")):
        x = read(path)
        assert not x["gate"]["all_controls_passed"]
        reason = x["gate"]["failure_reason"]
        counts = {}
        if x["gate"]["failure_stage"] == "blind_parity_judge":
            try:
                payload = json.loads(reason)
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("summary"), str):
                reason = payload["summary"]
                counts = {
                    name: len(payload.get(name, []))
                    for name in ("fn_issues", "fp_issues", "brittle_assertions")
                }
        history.append(
            {
                "id": x["id"],
                "at": x["created_at"],
                "bundle_sha256": x["gate"]["bundle_sha256"],
                "stage": x["gate"]["failure_stage"],
                "reason": reason,
                "issue_counts": counts,
                "record_sha256": digest(x),
            }
        )
    data["rejected_reviews"] = history
    include("rejections.json", encoded(history))
    revisions = {}
    for folder in sorted((BASE / "reviews").iterdir()):
        for path in sorted(folder.glob("*.json")):
            if path.name.endswith(".error.json"):
                continue
            review = read(path)
            assert review["request_sha256"] == path.stem
            revisions[path.stem] = {
                "task": folder.name,
                "draft_sha256": review.get("draft_sha256"),
                "protocol": review.get("protocol", "initial"),
                "model": review["reviewer"],
                "weight_sha256": review["weight_sha256"],
                "weight_revision": review.get(
                    "weight_revision", "bc640142c66e1fdd12af0bd68f40445458f3869b"
                ),
                "started_at": review.get("started_at"),
                "completed_at": review.get("completed_at"),
                "elapsed_sec": review.get("elapsed_sec"),
                "gpu_calibration_sha256": review.get("gpu_calibration_sha256"),
                "status": review["verdict"]["verdict"],
                "usage": review["usage"],
            }
    for row in revisions.values():
        draft = row["draft_sha256"]
        if draft:
            earlier = revisions[draft]
            assert earlier["task"] == row["task"]
            assert earlier["weight_sha256"] == row["weight_sha256"]
            assert not earlier["draft_sha256"]
            earlier["rechecked"] = True
    include("reviews.json", encoded(revisions))
    record, report = check_record()
    include("calibration.json", encoded({"checks": report, "evidence": record}))
    previous_code, previous_result = coder_check(earlier=True)
    include(
        "reviewer-check-v3.json",
        encoded({"checks": previous_result, "evidence": previous_code}),
    )
    code_record, code_report = coder_check()
    include(
        "reviewer-check.json", encoded({"checks": code_report, "evidence": code_record})
    )
    reasoning_record, reasoning_report = check_reasoner()
    include(
        "reasoner-check.json",
        encoded({"checks": reasoning_report, "evidence": reasoning_record}),
    )
    suite_record, suite_report = suite_check()
    include(
        "suite-check.json", encoded({"checks": suite_report, "evidence": suite_record})
    )
    data["reviewer_check_sha256"] = digest(suite_record)
    # Keep a rejected hardware pilot separate from all production bindings.
    key = "bfc81ca44e9b49a64a7c178e7fb473a14e0e491cf737221d1419d3cd8b31f721"
    pilot = read(CLOUD / "calibration" / "gpu" / (key + ".json"))
    assert digest(pilot) == key and pilot["baseline_sha256"] == digest(suite_record)
    assert all(r["gpu_calibration_sha256"] != key for r in revisions.values())
    inputs = {x["id"]: x["preliminary"]["request_sha256"] for x in suite_record["fixtures"]}
    assert inputs == {x["id"]: x["preliminary"]["request_sha256"] for x in pilot["fixtures"]}
    failed = [x["id"] for x in pilot["fixtures"] if x["observed"]["verdict"] != suite_report[x["id"]]]
    assert failed == ["repair-42"]
    include("excluded-a100.json", encoded(dict(sha256=key, disagreements=failed, evidence=pilot)))
    include("telemetry-probes.json", encoded(telemetry_check()))
    include("audit.json", encoded(data["audit"]))
    include("recovery.json", encoded(read(BASE / "recovery.json")))
    include(
        "selection.json",
        encoded({"baseline": data["baseline"], "rounds": data["rounds"]}),
    )
    include("method.md", (SOURCE / "method.md").read_bytes())
    include("scores.csv", csv_rows(data["scores"]))
    include("variants.csv", csv_rows(data["variants"]))
    include("evaluations.csv", csv_rows(data["trials"]))
    include(
        "starters.csv",
        csv_rows(
            [
                dict(
                    seed=x["seed"],
                    fingerprint=x["fingerprint"],
                    passed=x["passed"],
                    trials=x["trials"],
                    source_copies=len(x["environments"]),
                    selected=int(i < 3),
                    **x["cell_passes"],
                )
                for i, x in enumerate(data["baseline"]["ranked"])
            ]
        ),
    )
    with transaction() as conn:
        usage = [
            dict(r)
            for r in conn.execute(
                "select run,model,ts,finish,status,reserved,usd,prompt,completion,cached,pricing,response_model from calls where run like '%--ts-%' order by ts,cid"
            )
        ]
    assert len(usage) == sum(data["audit"]["evaluation_requests"].values())
    include("usage.csv", csv_rows(usage))
    lengths = derive_limit_analysis(data, usage)
    data["limit_analysis"] = lengths
    include("response-lengths.json", encoded(lengths))
    speed = derive_performance(data, usage)
    data["performance"] = speed
    include("performance.json", encoded(speed))
    for directory in ("hardware", "performance"):
        for path in sorted((BASE / directory).glob("*.json")):
            assert digest(read(path)) == path.stem
            include(directory + "/" + path.name, path.read_bytes())
    if "COMPUTE_SHA256" in os.environ:
        key = os.environ["COMPUTE_SHA256"]
        assert len(key) == 64 and int(key, 16) > 0
        raw = (CLOUD / "compute" / (key + ".json")).read_bytes()
        assert digest(raw) == key
        charges = json.loads(raw)
        jobs = charges["records"]
        assert len({j["id"] for j in jobs}) == len(jobs)
        assert all(
            j["name"].startswith("atlas-")
            and j["hardware"]
            in {
                "cpu-basic",
                "cpu-upgrade",
                "cpu-performance",
                "cpu-xl",
                "rtx-pro-6000",
                "a100-large",
                "h200",
                "l40sx1",
                "l4x1",
            }
            for j in jobs
        )
        assert all(
            abs(j["usd_estimate"] - (j["usd_hour"] * j["seconds"] / 3600)) < 1e-7
            for j in jobs
        )
        assert (
            abs(sum(j["usd_estimate"] for j in jobs) - charges["estimate_usd"]) < 1e-5
        )
        assert charges["estimate_usd"] <= data["audit"]["jobs_budget_usd"]
        include("jobs.csv", csv_rows(jobs))
        data["compute"] = {k: v for k, v in charges.items() if k != "records"}
        data["compute"]["sha256"] = key
    include("snapshot.json", encoded(data))
    report = table(data).replace(
        "## Selected starting states", brief(study) + "\n## Selected starting states"
    )
    appendix = describe_limit_analysis(lengths) + "\n" + describe_performance(speed)
    report = report.replace(
        "## Spend and recovery",
        appendix
        + "\n[Performance records]("
        + "https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/main/atlas/evolution/performance.json)\n\n## Spend and recovery",
    )
    if "compute" in data:
        estimate = data["compute"]
        line = (
            f"Compute on [HF Jobs](https://huggingface.co/spaces/burtenshaw/agent-artifacts/resolve/main/atlas/evolution/jobs.csv) "
            f"cost an estimated USD {estimate['estimate_usd']:.3f} through {estimate['as_of'][:16].replace('T', ' ')} UTC. "
            "This estimate uses elapsed runtime and listed hourly rates. It excludes later work and this export. The final invoice may differ."
        )
        report = report.replace(
            "## Spend and recovery", "## Spend and recovery\n\n" + line
        )
    if receipts:
        n = len(receipts)
        replay_note = (
            f"Independent HF Jobs reproduced **{6 * n} grades and {5 * n} controls in {n}/{len(images)} exported starter images**. "
            "Each check compared the submitted files, reward, test names and failed cases with the original evidence. "
            "The [replay records](https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/main/atlas/evolution/image-replays.json) identify the source releases and HF image digests. No solver requests were repeated."
        )
        report = report.replace(
            "## How scores changed", replay_note + "\n\n## How scores changed"
        )
    include("results.md", report.encode())
    dashboard, body = render(data)
    html_local, _ = render(data, offline=True)
    include("dashboard.zip", package({ENTRY: dashboard, "atlas.html": original}, True))
    offline = {ENTRY: html_local, "atlas.html": original, **originals}
    offline.update({SLUG + k: v for k, v in files.items() if k != "dashboard.zip"})
    include("evidence.zip", package(offline, True))
    include(
        "SHA256SUMS",
        "".join(digest(files[k]) + "  " + k + "\n" for k in sorted(files)).encode(),
    )
    out = {SLUG + k: v for k, v in files.items()}
    out[ENTRY] = clean(ENTRY, dashboard)
    out["index.html"] = clean("index.html", integrate(original, body))
    assert all(n in {"index.html", ENTRY} or n.startswith(SLUG) for n in out)
    assert all(digest(out[SLUG + "controls/" + e + ".json"]) for e in images)
    return out


def private(api, commit=None):
    info = api.space_info(SPACE)
    assert info.private and info.sdk == "static"
    if commit:
        assert info.sha == commit, "Space changed since the requested parent"
    return info.sha


def hashes(files):
    return {name: digest(raw) for name, raw in files.items()}


def build_release():
    api = HfApi()
    assert api.whoami()["name"] == "burtenshaw"
    expected = os.environ["SPACE_PARENT"]
    private(api, expected)
    original = download(expected, "atlas.html")
    assert digest(original) == BASE_DIGEST
    previous = download(expected, "index.html")
    if expected == BASE_COMMIT:
        assert digest(previous) == BASE_DIGEST
        assert not any(
            n.startswith(SLUG) or n == ENTRY
            for n in api.list_repo_files(SPACE, repo_type="space", revision=expected)
        )
        prior = {}
    else:
        ledger = read(RELEASES / (expected + ".json"))
        assert ledger["commit"] == expected
        prior = ledger["hashes"]
        assert digest(previous) == prior["index.html"]
    data = read(Path("/tmp/audited.json"))
    images = read(Path("/tmp/portable.json"))
    files = render_release(data, images, original)
    assert prior.keys() <= files.keys()
    for path in prior:
        if path.startswith(
            tuple(
                SLUG + n + "/"
                for n in ("traces", "verdicts", "controls", "checks", "bundles")
            )
        ):
            assert digest(files[path]) == prior[path], (
                "An immutable evidence file changed"
            )
    targets = Path("/tmp/dashboard-check")
    targets.mkdir(exist_ok=True)
    (targets / "response-lengths.json").write_bytes(files[SLUG + "response-lengths.json"])
    figure = render_figure(data)
    if figure:
        (targets / "summary.html").write_bytes(clean("summary.html", figure[0]))
        (targets / "scores.csv").write_bytes(clean("scores.csv", figure[1]))
    for name in ("index.html", ENTRY, "atlas.html"):
        (targets / name).write_bytes(original if name == "atlas.html" else files[name])
    with zipfile.ZipFile(io.BytesIO(files[SLUG + "evidence.zip"])) as evidence:
        (targets / "offline.html").write_bytes(evidence.read(ENTRY))
        (targets / "paths.json").write_bytes(encoded(evidence.namelist()))
    print(
        "Release candidates",
        len(files),
        "files",
        sum(map(len, files.values())),
        "bytes",
    )
    if os.environ.get("TEST_DASHBOARD") == "1":
        import subprocess

        subprocess.run(
            ["/tmp/browser/bin/python", str(SOURCE / "test_portal.py")],
            check=True,
            env={"PATH": "/usr/bin:/bin", "HOME": "/tmp/qa-home", "LANG": "C.UTF-8"},
        )
        if figure:
            board_names = ["summary.png", "scores.csv"]
            speed_chart = render_speed_chart(data["performance"])
            if speed_chart:
                (targets / "speed.png").write_bytes(speed_chart[0])
                (targets / "speed.csv").write_bytes(clean("speed.csv", speed_chart[1]))
                board_names.extend(["speed.png", "speed.csv"])
            board = (
                CLOUD
                / "summaries"
                / os.environ["INPUT_SHA256"]
                / os.environ["SOURCE_COMMIT"]
            )
            board.mkdir(exist_ok=True, parents=True)
            for name in board_names:
                artifact = (targets / name).read_bytes()
                if name.endswith(".png"):
                    assert (
                        artifact.startswith(b"\x89PNG")
                        and 3000 < len(artifact) < 4_000_000
                    )
                path = board / name
                if not path.exists():
                    path.write_bytes(artifact)
                assert path.read_bytes() == artifact
                print("Verified aggregate", name, digest(artifact))
    if os.environ["PUBLISH_MODE"] == "check":
        print("Private dry run completed, no Hub edits")
        return
    assert os.environ["PUBLISH_MODE"] == "publish"
    publish(api, expected, files, prior, data)


def save_receipt(commit, known, data, final):
    RELEASES.mkdir(parents=True, exist_ok=True)
    content = {
        "commit": commit,
        "checkpoint": data["checkpoint"],
        "grades": data["audit"]["trials"],
        "complete_export": final,
        "hashes": known,
    }
    dest = RELEASES / (commit + ".json")
    if not dest.exists():
        dest.write_bytes(encoded(content))
    assert read(dest) == content


def publish(api, expected, files, prior, data):
    # Send immutable per-trial attachments first and replace the dashboard and
    # aggregate files in the last, single commit. Every write has a parent guard.
    known = prior.copy()
    changes = [k for k, v in files.items() if digest(v) != known.get(k)]
    secondary = [k for k in changes if k.startswith(SLUG) and "/" in k[len(SLUG) :]]
    primary = [k for k in changes if k not in secondary]
    batches = [secondary[n : n + 75] for n in range(0, len(secondary), 75)] + [primary]
    assert len(primary) < 80 and "index.html" in primary and ENTRY in primary
    parent = expected
    for i, batch in enumerate(batches):
        private(api, parent)
        commit = api.create_commit(
            repo_type="space",
            repo_id=SPACE,
            parent_commit=parent,
            commit_message=f"Atlas Tasksmith · {data['audit']['trials']}/216 grades · {i + 1}/{len(batches)}",
            operations=[
                CommitOperationAdd(path_in_repo=k, path_or_fileobj=files[k])
                for k in batch
            ],
        )
        parent = commit.oid
        known.update({k: digest(files[k]) for k in batch})
        print("Private Hub commit", parent, len(batch), "files")
        save_receipt(parent, known, data, i == len(batches) - 1)
    private(api, parent)
    # Compare every Git blob or LFS checksum remotely. Fetch key artifacts as well.
    verified = set()
    for item in api.list_repo_tree(
        SPACE, recursive=True, repo_type="space", revision=parent
    ):
        if item.path not in files:
            continue
        raw = files[item.path]
        if item.lfs:
            assert item.lfs.sha256 == digest(raw)
        else:
            assert (
                item.blob_id
                == hashlib.sha1(
                    b"blob " + str(len(raw)).encode() + b"\0" + raw
                ).hexdigest()
            )
        verified.add(item.path)
    assert verified == files.keys()
    for name in [
        "index.html",
        ENTRY,
        SLUG + "snapshot.json",
        SLUG + "results.md",
        SLUG + "tasks.zip",
        SLUG + "evidence.zip",
    ]:
        assert download(parent, name) == files[name]
    assert digest(download(parent, "atlas.html")) == BASE_DIGEST
    private(api, parent)
    print("Verified", len(verified), "files and intact original dashboard at", parent)


if __name__ == "__main__":
    build_release()
