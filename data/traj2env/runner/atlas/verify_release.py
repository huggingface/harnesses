"""Verify all published bytes against private Hub objects and check offline bundles."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from harbor.models.task.task import Task
from huggingface_hub import HfApi

from .audit import verify_controls
from .publish import PUBLICATION
from .spec import HUB, REV, ROOT, SPACE, SPACE_URL, digest, read


def object_matches(remote, raw: bytes) -> bool:
    if remote.size != len(raw):
        return False
    if remote.lfs:
        return remote.lfs.sha256 == digest(raw)
    # Git blob identifiers are SHA-1 checksums over the object header and bytes.
    header = b"blob " + str(len(raw)).encode() + b"\0"
    return (
        remote.blob_id == hashlib.sha1(header + raw, usedforsecurity=False).hexdigest()
    )


def check_published(data, complete=False):
    api = HfApi(endpoint=HUB)
    info = api.space_info(SPACE)
    assert info.private and info.sdk == "static"
    state = read(ROOT / "published.json")
    assert state["commit"] == info.sha
    tree = {
        item.path: item
        for item in api.list_repo_tree(
            SPACE, repo_type="space", revision=info.sha, recursive=True
        )
        if hasattr(item, "blob_id")
    }
    expected = state["hashes"]
    for key, checksum in expected.items():
        assert (
            key in tree
            and (key in ("atlas.html", "index.html") or key.startswith("atlas/"))
            and ".." not in key
        )
        raw = (
            PUBLICATION / ("atlas.html" if key == "index.html" else key)
        ).read_bytes()
        if digest(raw) != checksum or not object_matches(tree[key], raw):
            raise ValueError("Mismatch for " + key)
    for stage in ("generation", "evaluation", "environments"):
        for r in data[stage]:
            for k, link in r.items():
                if k == "url" or k.endswith("_url"):
                    assert link.startswith(SPACE_URL + "/")
                    path = unquote(urlsplit(link).path).split("/main/", 1)[1]
                    assert path in expected
            if r["status"] == "done":
                assert r["url"] and r["verifier_url"]
            elif complete:
                raise ValueError("Incomplete row " + r["id"])
    print(
        "Hub revision",
        info.sha,
        "verified",
        len(expected),
        "file hashes and all trial links.",
    )
    return len(expected)


def check_pack(base, expected):
    with (
        zipfile.ZipFile(base / "environments.zip") as z,
        tempfile.TemporaryDirectory() as tmp,
    ):
        assert z.testzip() is None
        manifest = json.loads(z.read("manifest.json"))
        assert manifest["source_revision"] == REV
        assert len(manifest["tasks"]) == len(expected) == 49
        assert {e["id"] for e in manifest["tasks"]} == set(expected)
        for item in manifest["tasks"]:
            eid = item["id"]
            env = expected[eid]
            assert (
                env["fingerprint"] == item["starter"]
                and env["provenance"] == item["source"]
            )
            control = z.read(f"controls/{eid}.json")
            assert (
                digest(control) == item["controls_sha256"]
                and control == (base / f"controls/{eid}.json").read_bytes()
            )
            verify_controls(json.loads(control))
            task = (base / f"tasks/{eid}.zip").read_bytes()
            assert digest(task) == item["task_zip_sha256"]
            root = Path(tmp) / eid
            with zipfile.ZipFile(io.BytesIO(task)) as bundle:
                assert set(bundle.namelist()) == set(item["files"])
                for p, checksum in item["files"].items():
                    rel = PurePosixPath(p)
                    if rel.is_absolute() or ".." in rel.parts:
                        raise ValueError("Invalid archive path")
                    raw = z.read(f"tasks/{eid}/{p}")
                    assert digest(raw) == checksum and raw == bundle.read(p)
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw)
                    if p.endswith(".sh"):
                        assert (
                            z.getinfo(f"tasks/{eid}/{p}").external_attr >> 16
                        ) & 0o111
                        target.chmod(0o755)
            assert Task(root).instruction
        print(
            "All 49 archived Harbor tasks match the individual bundles and control evidence."
        )


def check_report(path):
    """Read every member and follow the offline dashboard's artifact links."""
    import re

    with zipfile.ZipFile(path) as package:
        names = set(package.namelist())
        assert len(names) == len(package.namelist())
        assert package.testzip() is None
        expected = {
            line[66:]: line[:64]
            for line in package.read("SHA256SUMS").decode().splitlines()
        }
        assert set(expected) == names - {"SHA256SUMS"}
        for name, checksum in expected.items():
            assert digest(package.read(name)) == checksum
            if name.startswith("atlas/"):
                assert digest((PUBLICATION / name).read_bytes()) == checksum
        text = package.read("atlas.html").decode()
        payload = re.search(
            r'<script type="application/json" id="snapshot">(.*?)</script>', text
        )
        assert payload
        summary = json.loads(payload[1])
        for field in ("method_url", "tasks_url", "audit_url", "usage_url"):
            if summary.get(field):
                assert summary[field] in names
        for category in ("generation", "evaluation", "environments"):
            for row in summary[category]:
                for k, v in row.items():
                    if (k == "url" or k.endswith("_url")) and v:
                        assert v in names
        print(f"Validated {len(names)} offline files and all local artifact links.")


def verify(*, complete=False):
    if not __debug__:
        raise RuntimeError("Run verification without Python optimization")
    base = PUBLICATION / "atlas"
    data = read(base / "snapshot.json")
    check_published(data, complete)
    with zipfile.ZipFile(base / "dashboard.zip") as z:
        assert z.namelist() == ["atlas.html"]
        assert z.read("atlas.html") == (PUBLICATION / "atlas.html").read_bytes()
    for stage, n in [("generation", 42), ("evaluation", 294), ("environments", 49)]:
        with (base / f"{stage}.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
            assert len(rows) == len(data[stage]) == n
            assert {r["id"] for r in rows} == {r["id"] for r in data[stage]}
            for raw, source in zip(rows, data[stage], strict=True):
                assert raw["status"] == source["status"]
                if source.get("reward") is not None:
                    assert float(raw["reward"]) == source["reward"]
    with (base / "usage.csv").open(newline="") as f:
        usage = list(csv.DictReader(f))
        for key, column in [("spent_usd", "usd"), ("reserved_usd", "reserved")]:
            assert abs(sum(float(r[column]) for r in usage) - data[key]) < 1e-8
        if complete:
            assert all(r["status"] != "inflight" for r in usage)
    if complete or data.get("report_url"):
        assert data["report_url"] and data["audit_url"]
        check_report(base / "report.zip")
        audit = read(base / "audit.json")
        assert audit["complete"] and audit["atif_scan_all"]
        assert audit["unique_sessions"] == 336 and audit["controls_checked"] == 196
        assert len(list((base / "traces").glob("*.json"))) == 336
        for stage in ("generation", "evaluation"):
            assert audit["stages"][stage]["passed"] == sum(
                x["reward"] for x in data[stage]
            )
    if complete or data.get("tasks_url"):
        assert data["tasks_url"]
        check_pack(base, {e["id"]: e for e in data["environments"]})
    print(
        "Offline dashboard and all 385 trial and environment rows match the snapshot."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    verify(complete=parser.parse_args().complete)
