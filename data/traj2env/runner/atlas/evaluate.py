"""Run all unstarted cells for an explicit set of verified environments."""

import argparse

from .execution import ensure_image
from .matrix import launch
from .spec import ENVS, RUNS, now, plan, read


def select(environments):
    valid = {r["id"] for r in plan()["environments"]}
    if (
        not environments
        or not set(environments) <= valid
        or len(set(environments)) != len(environments)
    ):
        raise ValueError("Supply distinct planned environment IDs")
    for eid in environments:
        trial = read(ENVS / eid / "record.json")
        if trial.get("status") != "done" or len(trial.get("controls", [])) != 4:
            raise ValueError("Unverified environment " + eid)
    return [
        r["id"]
        for r in plan()["evaluation"]
        if r["env"] in environments and not (RUNS / r["id"] / "record.json").exists()
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("environments", nargs="+")
    p.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    a = p.parse_args()
    jobs = select(a.environments)
    if jobs:
        print(now(), "Environments", a.environments, flush=True)
        for eid in a.environments:
            ensure_image(eid)
        launch(jobs, workers=a.workers)
    else:
        print("No unstarted runs selected.")
