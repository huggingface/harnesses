"""Pinned Atlas design. Importing this module never contacts the Hub."""

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

SOURCE = "burtenshaw/traj2env-atlas"
REV = "7d3f7b421d9d06b9c5a625661b1dbb13c29fdf59"
SPACE = "burtenshaw/agent-artifacts"
HUB = "https://huggingface.co"
BASE_URL = f"{HUB}/datasets/{SOURCE}"
SPACE_URL = f"{HUB}/spaces/{SPACE}"
DASHBOARD_URL = SPACE_URL + "?p=atlas.html"
BUDGET_USD = 500
MODEL_IDS = {
    "inkling": "thinkingmachines/Inkling-2-Mini",
    "qwen": "Qwen/Qwen4-35B-A3B",
    "glm": "zai-org/GLM-5.3-Flash",
}
HARNESSES = {"pi": "1.10.0", "opencode": "1.19.6"}
CELLS = {
    f"{h}-{m}": (h, model) for h, (m, model) in product(HARNESSES, MODEL_IDS.items())
}
SEEDS = {
    "template": ("uc6-template-atlas", "Billing card template", 6, 25),
    "preview": ("cyber-airflow-pr-71279-ts-g1", "Nested JSON previews", 1, 10),
    "catalog": ("cyber-fixed-iceberg-4520-ts-g1", "Catalog snapshots", 1, 11),
    "telemetry": ("cyber-fixed-logfire-903-ts-g1", "Telemetry redaction", 1, 10),
    "queue": ("cyber-fixed-moto-3924-ts-g1", "Queue retention", 1, 12),
    "history": ("cyber-track-a-14c9b529-ts-g1", "Chat history limits", 11, 13),
    "cache": ("cyber-track-a-pkg-2e77a38b-ts-g1", "Customer cache limits", 2, 8),
}
HERE = Path(__file__).resolve().parent.parent
ROOT = HERE / "private"
INPUTS = ROOT / "inputs"
RUNS = ROOT / "runs"
ENVS = ROOT / "envs"


def now():
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    return hashlib.sha256(data).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        raw = (
            data
            if isinstance(data, bytes)
            else (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()
        )
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def plan():
    seeds = [
        {
            "id": k,
            "title": title,
            "url": f"{BASE_URL}/blob/{REV}/trajectories/{name}.json",
            "before": before,
            "total": total,
        }
        for k, (name, title, before, total) in SEEDS.items()
    ]
    cells = [{"id": k, "harness": h, "model": model} for k, (h, model) in CELLS.items()]
    gen = [
        {"id": f"{s}--{c}", "seed": s, "cell": c, "status": "pending"}
        for s, c in product(SEEDS, CELLS)
    ]
    envs = [
        {
            "id": f"{s}--{c}",
            "seed": s,
            "cell": c if c != "original" else None,
            "status": "pending",
        }
        for s, c in product(SEEDS, ["original", *CELLS])
    ]
    ev = [
        {
            "id": f"{e['id']}--by--{c}",
            "env": e["id"],
            "seed": e["seed"],
            "cell": c,
            "status": "pending",
        }
        for e, c in product(envs, CELLS)
    ]
    return {
        "updated_at": now(),
        "source_url": f"{BASE_URL}/tree/{REV}/trajectories",
        "budget_usd": BUDGET_USD,
        "spent_usd": 0,
        "reserved_usd": 0,
        "cells": cells,
        "seeds": seeds,
        "generation": gen,
        "environments": envs,
        "evaluation": ev,
    }


def source_path(seed):
    return INPUTS / (SEEDS[seed][0] + ".json")


def fetch():
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(endpoint=HUB)
    if api.whoami()["name"] != "burtenshaw":
        raise ValueError("Wrong Hub account")
    assert api.dataset_info(SOURCE, revision=REV).sha == REV
    for seed in SEEDS:
        dest = source_path(seed)
        src = Path(
            hf_hub_download(
                SOURCE,
                "trajectories/" + dest.name,
                repo_type="dataset",
                revision=REV,
                endpoint=HUB,
                cache_dir=ROOT / "cache",
            )
        )
        save(dest, src.read_bytes())
    save(
        INPUTS / "manifest.json",
        {
            "revision": REV,
            "dataset": SOURCE,
            "files": {
                source_path(s).name: digest(source_path(s).read_bytes()) for s in SEEDS
            },
        },
    )
