"""Machine-readable scores with separate raw, starter-weighted and matched comparisons."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import PurePosixPath
from statistics import mean, median

from .spec import REV, SPACE_URL, digest


def tool_stats(trace):
    """Use recorded OpenEnv actions only, excluding provisioning and reference edits."""
    rejected = missing = writes = 0
    for event in trace["steps"]:
        meta = event.get("extra", {})
        if meta.get("origin") != "agent_tool":
            continue
        action = meta.get("action", {})
        for call in event.get("tool_calls", []):
            if call["function_name"] == "rejected_action":
                rejected += 1
                if action.get("op") in {"edit", "write", "read"} and not action.get(
                    "path"
                ):
                    missing += 1
            if call["function_name"] == "Write":
                writes += 1
    return {
        "rejected_actions": rejected,
        "missing_paths": missing,
        "source_writes": writes,
    }


def csv_file(columns, records):
    result = io.StringIO(newline="")
    writer = csv.DictWriter(result, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in records:
        safe = {
            k: (
                "'" + x
                if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@"))
                else x
            )
            for k, x in row.items()
        }
        writer.writerow(safe)
    return result.getvalue().encode("utf-8")


def avg(values):
    return mean(values) if values else None


def unit_rates(rows):
    """Share one vote among rows with the same fingerprint."""
    groups = defaultdict(list)
    for t in rows:
        groups[t["fingerprint"]].append(t["reward"])
    return avg([mean(vals) for vals in groups.values()])


def results(data):
    cells = {c["id"]: c for c in data["cells"]}
    envs = {e["id"]: e for e in data["environments"]}
    trials = []
    for stage in ("generation", "evaluation"):
        for row in data[stage]:
            eid = row.get("env", row["seed"] + "--original")
            env = envs[eid]
            cell = cells[row["cell"]]
            trials.append(
                dict(
                    row,
                    stage=stage,
                    env=eid,
                    producer=env["cell"] or "original",
                    harness=cell["harness"],
                    model=cell["model"],
                    provenance=env.get("provenance"),
                    fingerprint=env.get("fingerprint"),
                    environment_url=env.get("url"),
                )
            )
    grouped = defaultdict(set)
    for t in trials:
        if t["status"] == "done" and t["stage"] == "evaluation":
            grouped[t["env"]].add(t["cell"])
    matched = {k for k, v in grouped.items() if v == set(cells)}
    stats = []
    for stage in ("generation", "evaluation"):
        for cell in cells.values():
            rows = [
                t for t in trials if t["stage"] == stage and t["cell"] == cell["id"]
            ]
            graded = [t for t in rows if t["status"] == "done"]
            shared = (
                [t for t in graded if t["env"] in matched]
                if stage == "evaluation"
                else []
            )
            stats.append(
                {
                    "stage": stage,
                    "cell": cell["id"],
                    "harness": cell["harness"],
                    "model": cell["model"],
                    "planned": len(rows),
                    "graded": len(graded),
                    "passed": sum(t["reward"] == 1 for t in graded),
                    "rate_limited_trials": sum(
                        bool(t.get("rate_limits")) for t in graded
                    ),
                    "rate_limit_responses": sum(
                        t.get("rate_limits", 0) for t in graded
                    ),
                    "trials_with_missing_path": sum(
                        bool(t.get("missing_paths")) for t in graded
                    ),
                    "unsolved_with_missing_path": sum(
                        t.get("reward") == 0 and bool(t.get("missing_paths"))
                        for t in graded
                    ),
                    "rejected_actions": sum(
                        t.get("rejected_actions", 0) for t in graded
                    ),
                    "missing_paths": sum(t.get("missing_paths", 0) for t in graded),
                    "source_writes": sum(t.get("source_writes", 0) for t in graded),
                    "raw_pass_rate": avg([t["reward"] for t in graded]),
                    "distinct_starters": len({t["fingerprint"] for t in graded}),
                    "starter_weighted_pass_rate": unit_rates(graded),
                    "fully_paired_environments": len(shared)
                    if stage == "evaluation"
                    else None,
                    "paired_starter_weighted_pass_rate": unit_rates(shared),
                    "median_tool_calls": median([t["tool_calls"] for t in graded])
                    if graded
                    else None,
                    "cost_usd": round(sum(t.get("cost_usd", 0) for t in rows), 9),
                    "graded_cost_usd": round(
                        sum(t.get("cost_usd", 0) for t in graded), 9
                    ),
                }
            )
    return trials, stats


def downloads(data):
    trials, stats = results(data)
    files = {}
    for stage in ("generation", "evaluation"):
        files[stage + ".csv"] = csv_file(
            [
                "stage",
                "id",
                "seed",
                "env",
                "producer",
                "provenance",
                "fingerprint",
                "cell",
                "harness",
                "model",
                "status",
                "reward",
                "termination",
                "attempt",
                "attempt_requests",
                "interruption_url",
                "tool_calls",
                "source_writes",
                "rejected_actions",
                "missing_paths",
                "requests",
                "provider_responses",
                "rate_limits",
                "provider_errors",
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "f2p_passed",
                "f2p_total",
                "p2p_passed",
                "p2p_total",
                "cost_usd",
                "reason",
                "url",
                "verifier_url",
                "environment_url",
            ],
            [t for t in trials if t["stage"] == stage],
        )
    files["environments.csv"] = csv_file(
        [
            "id",
            "seed",
            "cell",
            "provenance",
            "fingerprint",
            "status",
            "before",
            "total",
            "reason",
            "url",
            "verifier_url",
            "continuation_url",
            "rejection_url",
        ],
        data["environments"],
    )
    files["scores.csv"] = csv_file(list(stats[0]), stats)
    return files


def pack_tasks(data, files):
    """Consolidate the verified Harbor task folders with a checksum manifest."""
    envs = data["environments"]
    if not envs or any(e["status"] != "done" for e in envs):
        raise ValueError("Only release the complete set")
    package = io.BytesIO()
    manifest = []

    def write(path, content):
        dest = PurePosixPath(path)
        if dest.is_absolute() or ".." in dest.parts or str(dest) != path:
            raise ValueError("Unexpected task path")
        info = zipfile.ZipInfo(path, date_time=(2026, 12, 15, 0, 0, 0))
        info.external_attr = (0o100755 if path.endswith(".sh") else 0o100644) << 16
        z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(package, "w") as z:
        for env in envs:
            rid = env["id"]
            task = files[f"atlas/tasks/{rid}.zip"]
            controls = files[f"atlas/controls/{rid}.json"]
            entry = {
                "id": rid,
                "source": env["provenance"],
                "starter": env["fingerprint"],
                "task_zip_sha256": digest(task),
                "controls_sha256": digest(controls),
                "files": {},
            }
            with zipfile.ZipFile(io.BytesIO(task)) as inner:
                for p in inner.namelist():
                    content = inner.read(p)
                    entry["files"][p] = digest(content)
                    write(f"tasks/{rid}/{p}", content)
            write(f"controls/{rid}.json", controls)
            manifest.append(entry)
        write(
            "manifest.json",
            (
                json.dumps({"source_revision": REV, "tasks": manifest}, indent=2) + "\n"
            ).encode(),
        )
        write(
            "README.md",
            f"""# Atlas tasks

The `tasks` directory contains {len(envs)} Harbor tasks, each named by seed and source. The `controls` directory records two successful fixes, a rejected no-op and a rejected change to the checks for every task. Each task has a portable Python Dockerfile. The checks ran on the equivalent offline Python image described in the [method]({SPACE_URL}/blob/main/atlas/method.md).

The generated `task.toml` files retain Repo2RLEnv's default generation label. The controls and fresh grades are independent evidence. They do not assert completion of a separate Repo2RLEnv quality profile. `manifest.json` contains SHA-256 digests for the files and names the origin of each repair.

Treat solution and verifier folders as evaluator-only. Give an agent only a starter and a task instruction, and execute generated code in an isolated environment.
""".encode(),
        )
    return package.getvalue()


def pack_report(data, files):
    """An offline viewer with the normalized, published evidence next to it."""
    import copy

    from .dashboard import render
    from .spec import SPACE_URL

    offline = copy.deepcopy(data)
    offline.pop("report_url", None)

    def local(url):
        for kind in ("blob", "resolve"):
            prefix = f"{SPACE_URL}/{kind}/main/"
            if url.startswith(prefix):
                name = url[len(prefix) :]
                if name not in files:
                    raise ValueError("Missing offline file " + name)
                return name
        return url

    for field in ("tasks_url", "method_url", "audit_url", "usage_url"):
        if offline.get(field):
            offline[field] = local(offline[field])
    for group in ("generation", "environments", "evaluation"):
        for row in offline[group]:
            for k, v in row.items():
                if (k == "url" or k.endswith("_url")) and v:
                    row[k] = local(v)
    package = io.BytesIO()
    checksums = {}

    def write(path, raw):
        rel = PurePosixPath(path)
        if rel.is_absolute() or ".." in rel.parts or str(rel) != path:
            raise ValueError("Invalid report path")
        entry = zipfile.ZipInfo(path, date_time=(2026, 12, 15, 0, 0, 0))
        entry.external_attr = 0o100644 << 16
        z.writestr(entry, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        checksums[path] = digest(raw)

    with zipfile.ZipFile(package, "w") as z:
        write("atlas.html", render(offline).encode())
        write(
            "README.md",
            b"""# Atlas evidence

Extract the full archive and open atlas.html. Run details open the adjacent ATIF traces, verifier JSON and Harbor tasks. The original pinned dataset and the Hub links in the Markdown and CSV files still require a Hub login. Only the dashboard uses relative file links.

The atlas directory contains all published trial data. The pilot folder is excluded from matrix scores. The environments archive contains the unpacked Harbor task folders, controls and their checksum manifest. The top-level SHA256SUMS covers this offline report.

Keep this material private. The task bundles contain reference solutions and verifiers for evaluator use.
""",
        )
        for path, raw in sorted(files.items()):
            if not path.startswith("atlas/") or path in (
                "atlas/dashboard.zip",
                "atlas/report.zip",
            ):
                continue
            write(path, raw)
        write(
            "SHA256SUMS",
            "".join(
                f"{sha}  {name}\n" for name, sha in sorted(checksums.items())
            ).encode(),
        )
    return package.getvalue()
