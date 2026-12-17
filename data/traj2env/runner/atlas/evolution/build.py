"""Materialize only children of scored and frozen parents with Tasksmith PR 1."""

from __future__ import annotations

import argparse
import fcntl

from harbor.models.task.task import Task
from tasksmith.track2 import evolve_track2_bundle

from ..spec import digest, now, read, save
from .author import AUTHOR, PROTECTED, REVIEWER, Author, prepare
from .plan import (
    BASE,
    BUNDLES,
    CHOICES,
    IMAGE,
    RECORDS,
    TS_REV,
    freeze,
    parent,
    parse,
    tasks,
)
from .review import Review
from .runtime import Backend, assert_image, check_receipt, names, starter


def build(eid):
    seed, h = parse(eid)
    assert eid in tasks(len(h))
    path = RECORDS / (eid + ".json")
    final = BUNDLES / eid
    if path.exists():
        record = read(path)
        check_receipt(final, record)
        return record
    source = prepare(seed) if len(h) == 1 else BUNDLES / parent(eid)
    if len(h) > 1:
        check_receipt(source, read(RECORDS / (source.name + ".json")))
    base = BASE / "build"
    base.mkdir(parents=True, exist_ok=True)
    with (base / (eid + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            raise RuntimeError("already built")
        if final.exists():
            raise RuntimeError("orphaned bundle")
        print(now(), "Evolving", source.name, "to", eid, flush=True)
        dest = base / eid
        backend = Backend()
        auth = Author(source, dest, Review(dest))
        log = BASE / "authoring" / (eid + ".jsonl")
        gate, meta = evolve_track2_bundle(
            source,
            dest,
            operator_name=CHOICES[h[-1]],
            llm_client=auth,
            sandbox_backend=backend,
            author_model=AUTHOR,
            reviewer_model=REVIEWER,
            fallback_reviewer_model=None,
            pinned_image_override=IMAGE,
            network_mode="no-network",
            verifier_mode="extend",
            max_solution_fixes=0,
            max_repairs=0,
            execution_before_parity=False,
            trajectory_path=log,
        )
        record = {
            "id": eid,
            "created_at": now(),
            "tasksmith_revision": TS_REV,
            "parent": source.name,
            "round": len(h),
            "family": seed,
            "history": h,
            "title": auth.stage["title"],
            "summary": auth.stage["summary"],
            "gate": gate.model_dump(mode="json"),
            "metadata": meta,
            "details": backend.details,
            "fingerprint": starter(dest).fingerprint,
            "authoring_calls": auth.calls,
            "stage_hashes": [digest(x) for x in auth.parts],
            "tests": len(names(dest)),
        }
        if not gate.all_controls_passed:
            save(BASE / "rejections" / eid / (digest(record) + ".json"), record)
            print(
                "Gate did not pass",
                eid,
                gate.failure_stage,
                gate.failure_reason[:1200],
                flush=True,
            )
            raise ValueError("Review required for " + eid)
        check_receipt(dest, record)
        assert Task(dest).instruction
        assert (
            (dest / PROTECTED)
            .read_text()
            .startswith((source / PROTECTED).read_text().rstrip())
        )
        assert len(names(dest)) >= len(names(source)) + 5
        assert source.name == parent(eid)
        assert all(
            starter(dest).files[k] == v
            for k, v in starter(source).files.items()
            if k != "checks/test_public.py"
        )
        if len(h) > 1:
            assert (
                read(RECORDS / (source.name + ".json"))["stage_hashes"]
                == record["stage_hashes"][:-1]
            )
        BUNDLES.mkdir(parents=True, exist_ok=True)
        dest.rename(final)
        save(path, record)
        print(now(), "Admitted", eid, record["tests"], flush=True)
        return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="+")
    a = p.parse_args()
    assert_image()
    freeze(0)
    failures = []
    for rid in a.jobs:
        try:
            build(rid)
        except Exception:  # noqa: BLE001 - collect the independent siblings before returning
            import traceback

            traceback.print_exc()
            failures.append(rid)
    if failures:
        raise SystemExit(f"Review required for {failures}")
