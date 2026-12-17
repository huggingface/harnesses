"""Explicit, resumable evaluations of approved Tasksmith children in fresh sessions."""

import argparse

from ..checkpoint import backup
from ..matrix import launch
from ..spec import read
from .plan import BUNDLES, RECORDS, parse, run_ids, score, tasks, trial
from .runtime import assert_image, check_receipt


def evaluate(eids, workers=3, retry=False, only=()):
    if not eids or len(eids) != len(set(eids)):
        raise ValueError("Specify distinct tasks")
    assert_image()
    jobs = []
    for eid in eids:
        _, history = parse(eid)
        if eid not in tasks(len(history)):
            raise ValueError("Unexpected lineage")
        check_receipt(BUNDLES / eid, read(RECORDS / (eid + ".json")))
        for rid in run_ids(eid):
            row = trial(rid)
            if only and row["cell"] not in only:
                continue
            if row["status"] == "done":
                continue
            if row["status"] == "pending" or (row["status"] == "failed" and retry):
                jobs.append(rid)
            else:
                raise ValueError("Investigate existing attempt for " + rid)
    if jobs:
        try:
            launch(jobs, workers=workers, retry=retry, evolved=True)
        finally:
            backup()
        errors = [
            (r, trial(r).get("reason")) for r in jobs if trial(r)["status"] != "done"
        ]
        if errors:
            raise RuntimeError(errors)
    for eid in eids:
        if all(trial(rid)["status"] == "done" for rid in run_ids(eid)):
            print(score(eid), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("eids", nargs="+")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--retry", action="store_true")
    p.add_argument("--only", nargs="+", default=[])
    a = p.parse_args()
    evaluate(a.eids, a.workers, a.retry, a.only)
