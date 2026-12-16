"""Prepare UltraTerminal's trainable tasks as a local Harbor task folder (train_slurm.sh's SPLIT).

    python prepare_data.py --out $ROOT/data/ultraterminal [--per-pool 4]

<out>/tasks/ holds the task folders and <out>/manifest.json lists them: train_slurm.sh takes SPLIT=<out> and
N_TASKS=<the count printed at the end>. The downloads are unpacked in <out>-download/, which can be removed after.

harness-hub/UltraTerminal is an inventory: its rows point at task folders in other public repos and archives
(`task_repo`, `task_revision`, `task_path`, `bundle_archive`), so it cannot be the launcher's `--split` directly. Here:

- every row the inventory does not exclude from training: `training_admissible` false or `usage` quarantine_only
  leaves out the 871 coding_baseline rows, and keeps the 14 coding_additions, 1,000 cyber_authorization,
  502 knowledge_work and 210 business_automation tasks (1,726 at the pinned revision);
- archives are checked against the inventory's `bundle_sha256`, folders are read at the pinned `task_revision`;
- the image: HF Sandboxes refuse references over 100 characters, and the cyber tasks name
  `public.ecr.aws/docker/library/python@sha256:...` (107); `python@sha256:...` is Docker Hub's copy, the same digest;
- network_mode `no-network` and `allowlist` -> `public` (HF Sandboxes enforce no policy and Harbor refuses to run a
  task asking for one), allowed_hosts / network_allow removed;
- memory raised to at least --memory-mb (the launcher's 4096 floor), never lowered;
- no HF token in the sandbox, an optional OpenAI key (the launcher's own fixes, which it skips for a local folder);
- task folders named `<rank>-<task id>`, ranks interleaving the pools, so each step mixes domains.

Every patched task.toml is parsed with Harbor's TaskConfig when Harbor is importable (run it with $ROOT/venv).
Neither <out> nor <out>-download may exist yet (or both are empty): nothing is deleted or overwritten.
"""

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import sys
import tarfile

from huggingface_hub import hf_hub_download, snapshot_download

REPO = "harness-hub/UltraTerminal"
REVISION = "59c283d557bf0605bb345cef6d5521bc93948484"
SPLITS = ("coding", "cyber", "knowledge_work")
# Docker Hub's copies of images whose reference is too long for HF Sandboxes (same digest, checked)
SHORT = {"public.ecr.aws/docker/library/": ""}
MAX_IMAGE = 100


def trainable(row):
    return row.get("training_admissible") is not False and row.get("usage") != "quarantine_only"


def short_image(image):
    if not image:
        return None  # the task builds its own (environment/Dockerfile)
    for prefix, new in SHORT.items():
        if image.startswith(prefix):
            return new + image[len(prefix):]
    return image


def patch(text, image, memory_floor):
    text = text.replace('"${OPENAI_API_KEY}"', '"${OPENAI_API_KEY:-}"')
    text = text.replace('HF_TOKEN = "${HF_TOKEN}"', 'HF_TOKEN = ""')
    text = re.sub(r"^memory_mb = (\d+).*$", lambda m: f"memory_mb = {max(int(m[1]), memory_floor)}", text, flags=re.M)
    text = re.sub(r'^memory = "(\d+)G"$', lambda m: f'memory = "{max(int(m[1]), memory_floor // 1024)}G"', text, flags=re.M)
    text = re.sub(r'^network_mode = "(no-network|allowlist)"$', 'network_mode = "public"', text, flags=re.M)
    text = re.sub(r"^(allowed_hosts|network_allow) = .*\n", "", text, flags=re.M)
    text = re.sub(r"^allow_internet = false$", "allow_internet = true", text, flags=re.M)
    if image is None:
        return text
    text, n = re.subn(r"^docker_image = .*$", f'docker_image = "{image}"', text, count=1, flags=re.M)
    if n == 0:
        text, n = re.subn(r"^\[environment\]\n", f'[environment]\ndocker_image = "{image}"\n', text, count=1, flags=re.M)
    if n == 0:
        text += f'\n[environment]\ndocker_image = "{image}"\n'
    return text


def fetch(rows, staging):
    """Each row's task folder under staging/<task_id>, from its archive or its pinned repo folder."""
    by_archive = collections.defaultdict(list)
    by_repo = collections.defaultdict(list)
    for r in rows:
        if r.get("bundle_archive"):
            by_archive[(r["task_repo"], r["bundle_archive"], r["bundle_sha256"])].append(r)
        else:
            by_repo[(r["task_repo"], r["task_revision"])].append(r)
    for (repo, archive, sha), members in by_archive.items():
        path = pathlib.Path(hf_hub_download(repo, archive, repo_type="dataset"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha:
            sys.exit(f"{repo}/{archive}: sha256 {digest}, the inventory says {sha}")
        unpacked = staging / "archives" / pathlib.Path(archive).name.removesuffix(".tar.gz")
        with tarfile.open(path) as tar:
            wanted = tuple(f"{r['task_path']}/" for r in members)
            tar.extractall(unpacked, members=[m for m in tar.getmembers() if m.name.startswith(wanted)], filter="data")
        for r in members:
            (unpacked / r["task_path"]).rename(staging / r["task_id"])
    for (repo, revision), members in by_repo.items():
        local = staging / "repos" / repo.replace("/", "__")
        snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=local,
                          allow_patterns=[f"{r['task_path']}/**" for r in members])
        for r in members:
            (local / r["task_path"]).rename(staging / r["task_id"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--memory-mb", type=int, default=4096)
    p.add_argument("--per-pool", type=int, default=0, help="at most N tasks of each pool (a smoke run); 0 for all")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = pathlib.Path(args.out)
    staging = out.with_name(f"{out.name}-download")
    for folder in (out, staging):
        if folder.exists() and any(folder.iterdir()):
            sys.exit(f"{folder} exists and is not empty: pick a new --out")
    rows = []
    for split in SPLITS:
        path = hf_hub_download(REPO, f"data/{split}.jsonl", repo_type="dataset", revision=args.revision)
        rows += [json.loads(line) for line in open(path)]
    kept = [r for r in rows if trainable(r)]
    images = {r["task_id"]: short_image(r["docker_image"]) for r in kept}
    too_long = [r for r in kept if len(images[r["task_id"]] or "") > MAX_IMAGE]
    kept = [r for r in kept if len(images[r["task_id"]] or "") <= MAX_IMAGE]
    if args.per_pool:
        by_pool = collections.defaultdict(list)
        for r in kept:
            by_pool[r["pool"]].append(r)
        rng = random.Random(args.seed)
        kept = [r for members in by_pool.values() for r in rng.sample(members, min(args.per_pool, len(members)))]
    print(f"{len(rows)} UltraTerminal rows: {len(kept)} kept {dict(collections.Counter(r['pool'] for r in kept))}, "
          f"{sum(not trainable(r) for r in rows)} excluded from training by the inventory, "
          f"{len(too_long)} left out for an image over {MAX_IMAGE} characters", flush=True)

    staging.mkdir(parents=True, exist_ok=True)
    fetch(kept, staging)

    try:
        from harbor.models.task.config import TaskConfig
    except ImportError:
        TaskConfig = None
        print("harbor not importable: task.toml files patched but not parsed", flush=True)

    # Interleave the pools: the k-th of a pool's n tasks sits near k/n, from a random start per pool
    rng = random.Random(args.seed)
    pools = collections.defaultdict(list)
    for r in kept:
        pools[r["pool"]].append(r)
    keyed = []
    for members in pools.values():
        rng.shuffle(members)
        start = rng.random()
        keyed += [((k + start) / len(members), r) for k, r in enumerate(members)]
    keyed.sort(key=lambda item: item[0])
    width = len(str(len(keyed)))
    tasks = out / "tasks"
    tasks.mkdir(parents=True)
    failed = []
    manifest = {"repo": REPO, "revision": args.revision, "tasks": [],
                "left_out_image": [{"task_id": r["task_id"], "image": r["docker_image"]} for r in too_long]}
    for rank, (_, r) in enumerate(keyed):
        src = staging / r["task_id"]
        toml = src / "task.toml"
        text = patch(toml.read_text(), images[r["task_id"]], args.memory_mb)
        if TaskConfig is not None:
            try:
                TaskConfig.model_validate_toml(text)
            except Exception as e:
                failed.append((r["task_id"], str(e).splitlines()[0]))
                continue
        toml.write_text(text)
        name = f"{rank:0{width}d}-{r['task_id']}"
        src.rename(tasks / name)
        manifest["tasks"].append({"folder": name, "task_id": r["task_id"], "pool": r["pool"],
                                  "image": images[r["task_id"]], "source_license": r.get("source_license")})
    manifest["failed_validation"] = [{"task_id": t, "error": e} for t, e in failed]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"prepared {len(manifest['tasks'])} tasks in {tasks} "
          f"({dict(collections.Counter(t['pool'] for t in manifest['tasks']))}); "
          f"{len(failed)} failed Harbor's parser{': ' + str(failed[:3]) if failed else ''}; \n"
          f"SPLIT={out} N_TASKS={len(manifest['tasks'])}; {staging} can be removed", flush=True)


if __name__ == "__main__":
    main()
