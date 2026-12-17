"""Publish a consistent private dashboard snapshot and its referenced files."""

from __future__ import annotations

import argparse
import fcntl
import io
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

from .dashboard import render
from .meter import transaction
from .spec import (
    DASHBOARD_URL,
    ENVS,
    HUB,
    ROOT,
    RUNS,
    SPACE,
    SPACE_URL,
    digest,
    plan,
    read,
    save,
)

PUBLICATION = ROOT / "publication"
INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Agent artifacts</title>
<meta name="referrer" content="no-referrer"><style>body{background:#f6f7f5;color:#142e2a;font:16px/1.55 system-ui,sans-serif;margin:0 auto;max-width:770px;padding:9vh 5vw}h1{font-size:clamp(2rem,6vw,4rem);letter-spacing:-.055em;margin:0 0 1em}h2{letter-spacing:-.025em;margin:0}a{display:block;border:1px solid #cbd9d4;background:#fff;color:inherit;text-decoration:none;border-radius:16px;padding:24px}a:hover,a:focus{border-color:#008167}small{font-weight:650;text-transform:uppercase;color:#3f7167;letter-spacing:.1em}p{color:#516560}b{color:#146350}</style></head>
<body>
<script>
(function () {
  var p = new URLSearchParams(location.search).get('p');
  if (p && /^[A-Za-z0-9][A-Za-z0-9._-]*(\\/[A-Za-z0-9][A-Za-z0-9._-]*)*\\.(html|png|svg|csv|json|md)$/.test(p) && p.indexOf('..') < 0) {
    location.replace(p + location.hash);
  }
})();
</script>
<small>Private workspace</small><h1>Agent artifacts</h1>
<a href="atlas.html"><h2>Atlas repair benchmark</h2><p>Compare Pi and OpenCode across three models. Review task controls, individual trials, and inference costs.</p><b>Open dashboard →</b></a>
</body></html>
"""
# Only known, inert results or task bundles are included. No native harness stdout,
# browser logs, prompts from outside the experiment, database or account settings.
SECRET = re.compile(rb"(?:hf_|fbt_|sk-|Bearer )[A-Za-z0-9_.+/=-]{20,}")


def check_bytes(raw):
    if SECRET.search(raw):
        raise ValueError("Possible credential, stopping publication")
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k) and os.environ[k].encode() in raw:
            raise ValueError("Credential, stopping publication")


def encoded(d):
    import json

    return (json.dumps(d, indent=2, ensure_ascii=False) + "\n").encode()


def task_zip(d):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted((d / "task").rglob("*")):
            if not p.is_file():
                continue
            if p.is_symlink() or p.stat().st_size > 1024 * 1024:
                raise ValueError("Review task file")
            rel = p.relative_to(d / "task")
            assert rel.parts[0] in (
                "instruction.md",
                "task.toml",
                "environment",
                "solution",
                "tests",
            )
            raw = p.read_bytes()
            check_bytes(raw)
            f = zipfile.ZipInfo(str(rel), date_time=(2026, 12, 15, 0, 0, 0))
            f.external_attr = (0o100755 if p.suffix == ".sh" else 0o100644) << 16
            z.writestr(f, raw, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def snapshot():
    from .exports import csv_file, tool_stats

    data = plan()
    additions = {}

    def include(path, raw, download=False):
        if not path.endswith(".zip"):
            check_bytes(raw)
        additions[path] = raw
        return f"{SPACE_URL}/{'resolve' if download else 'blob'}/main/{path}"

    with transaction() as con:
        charges = {
            r[0]: r[1]
            for r in con.execute("SELECT run,sum(usd) FROM calls GROUP BY run")
        }
        events = {
            r[0]: {
                "provider_responses": r[1],
                "rate_limits": r[2],
                "provider_errors": r[3],
            }
            for r in con.execute(
                "SELECT run, sum(status='200'),sum(status='429'),sum(status NOT IN ('200','429','inflight')) FROM calls GROUP BY run"
            )
        }
        columns = [
            "run",
            "model",
            "response_model",
            "ts",
            "finish",
            "status",
            "prompt",
            "completion",
            "cached",
            "usd",
            "reserved",
        ]
        usage = [
            dict(row)
            for row in con.execute(
                "SELECT " + ",".join(columns) + " FROM calls ORDER BY ts,cid"
            )
        ]
        data["unreported_usd"] = sum(
            u["reserved"] for u in usage if u["status"] != "inflight"
        )
        data["unreported_calls"] = sum(
            bool(u["reserved"]) for u in usage if u["status"] != "inflight"
        )
        data["spent_usd"] = sum(charges.values())
        data["reserved_usd"] = con.execute(
            "SELECT coalesce(sum(reserved),0) FROM calls"
        ).fetchone()[0]
    data["usage_url"] = include("atlas/usage.csv", csv_file(columns, usage), True)
    for group in ("generation", "environments", "evaluation"):
        for row in data[group]:
            rid = row["id"]
            is_env = group == "environments"
            d = (ENVS if is_env else RUNS) / rid
            rp = d / "record.json"
            if rp.exists():
                r = read(rp)
                for field in ("status", "reward", "reason", "fingerprint"):
                    if field in r and r[field] is not None:
                        row[field] = r[field]
                if not is_env:
                    row["attempt"] = r.get("attempt", 1)
                    if row["attempt"] > 1:
                        interrupted = []
                        for number in range(1, row["attempt"]):
                            prev = d / f"attempt-{number}"
                            meta = read(prev / "record.json")
                            if (
                                meta["status"] == "done"
                                or (prev / "verifier.json").exists()
                            ):
                                raise ValueError("Unexpected graded retry")
                            failed_trace = next(
                                (
                                    read(prev / k)
                                    for k in (
                                        "incomplete.json",
                                        "active-trajectory.json",
                                    )
                                    if (prev / k).is_file()
                                ),
                                None,
                            )
                            interrupted.append(
                                {
                                    "id": rid,
                                    "attempt": number,
                                    "started_at": meta["started_at"],
                                    "ended_at": meta.get("completed_at"),
                                    "reason": meta.get("reason"),
                                    "graded": False,
                                    "trace": failed_trace,
                                }
                            )
                        row["interruption_url"] = include(
                            f"atlas/interruptions/{rid}.json",
                            encoded({"prior_attempts": interrupted}),
                        )
                if is_env:
                    row["provenance"] = r.get(
                        "provenance", "agent_repair" if row["cell"] else "original"
                    )
                    if row.get("reason") == "ok":
                        row.pop("reason")
                if r.get("status") == "done":
                    if is_env:
                        r["provenance"] = row["provenance"]
                        row.update(
                            before=r["preserved_tests"],
                            total=r["preserved_tests"] + r["new_tests_passed"],
                        )
                        if row["provenance"] == "reference_continuation":
                            row["continuation_url"] = include(
                                f"atlas/continuations/{rid}.json",
                                (d / "continuation.json").read_bytes(),
                            )
                            row["rejection_url"] = include(
                                f"atlas/direct-rejections/{rid}.json",
                                (d / "direct-rejection.json").read_bytes(),
                            )
                        row["url"] = include(
                            f"atlas/tasks/{rid}.zip", task_zip(d), True
                        )
                        row["verifier_url"] = include(
                            f"atlas/controls/{rid}.json", encoded(r)
                        )
                    else:
                        row["url"] = include(
                            f"atlas/traces/{rid}.json",
                            (d / "trajectory.json").read_bytes(),
                        )
                        from .recover import ending

                        trace = read(d / "trajectory.json")
                        r["termination"] = ending(trace, r["termination"])
                        row.update(events.get(rid, {}))
                        row.update(tool_stats(trace))
                        row["termination"] = r["termination"]
                        row["tool_calls"] = r["tool_calls"]
                        row["attempt_requests"] = read(d / "harness.json")[
                            "proxy_requests"
                        ]
                        v = read(d / "verifier.json")
                        if v.get("parse_status") == "ok":
                            for key in (
                                "f2p_total",
                                "f2p_passed",
                                "p2p_total",
                                "p2p_passed",
                            ):
                                row[key] = v.get(key)
                        for key in (
                            "requests",
                            "prompt_tokens",
                            "completion_tokens",
                            "cached_tokens",
                        ):
                            row[key] = r.get(key)
                        assert (
                            v["reward"] == row["reward"]
                            and v["evaluation_status"] == "graded"
                        )
                        v.update(
                            trial={
                                k: r[k]
                                for k in (
                                    "id",
                                    "env",
                                    "seed",
                                    "cell",
                                    "stage",
                                    "attempt",
                                    "started_at",
                                    "completed_at",
                                    "tool_calls",
                                    "termination",
                                    "prompt_tokens",
                                    "completion_tokens",
                                    "trace_sha256",
                                )
                                if k in r
                            }
                        )
                        if row.get("rate_limits") or row.get("provider_errors"):
                            v["provider_events"] = events[rid]
                        row["verifier_url"] = include(
                            f"atlas/verdicts/{rid}.json", encoded(v)
                        )
            elif group == "evaluation":
                env = ENVS / row["env"] / "record.json"
                if env.exists() and read(env)["status"] == "skipped":
                    row.update(status="skipped", reason="No verified environment")
            if not is_env:
                row["cost_usd"] = charges.get(rid, 0.0)
    for key in ("generation", "environments", "evaluation"):
        print(key, dict(Counter(r["status"] for r in data[key])), flush=True)
    print(
        "HF inference, USD",
        round(data["spent_usd"], 6),
        "reserved",
        round(data["reserved_usd"], 6),
        flush=True,
    )
    from .exports import downloads, pack_report, pack_tasks
    from .method import method

    for rec in (ROOT / "pilot").glob("*/record.json"):
        d = rec.parent
        include(f"atlas/pilot/{d.name}.json", (d / "trajectory.json").read_bytes())
        include(
            f"atlas/pilot/{d.name}-verifier.json", (d / "verifier.json").read_bytes()
        )
    data["method_url"] = include("atlas/method.md", method().encode())
    for name, content in downloads(data).items():
        include("atlas/" + name, content, True)
    if all(e["status"] == "done" for e in data["environments"]):
        data["tasks_url"] = include(
            "atlas/environments.zip", pack_tasks(data, additions), True
        )
    audited = ROOT / "audit.json"
    if audited.is_file() and all(
        row["status"] == "done"
        for key in ("generation", "environments", "evaluation")
        for row in data[key]
    ):
        evidence = read(audited)
        if not (
            evidence["complete"]
            and evidence["atif_scan_all"]
            and evidence["unique_sessions"] == 336
            and evidence["controls_checked"] == 196
        ):
            raise ValueError("The final archive needs a complete, scanned audit")
        if abs(evidence["accounting"]["spent_usd"] - data["spent_usd"]) > 1e-8:
            raise ValueError("Spend changed after audit")
        data["audit_url"] = include("atlas/audit.json", encoded(evidence))
        data["report_url"] = f"{SPACE_URL}/resolve/main/atlas/report.zip"
    include("atlas/snapshot.json", encoded(data))
    from .table import report

    html = render(data).encode("utf-8")
    include("atlas.html", html)
    include("atlas/results.md", report(data).encode())
    package = io.BytesIO()
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            zipfile.ZipInfo("atlas.html", date_time=(2026, 12, 15, 0, 0, 0)),
            html,
            compress_type=zipfile.ZIP_DEFLATED,
        )
    include("atlas/dashboard.zip", package.getvalue(), True)
    if data.get("report_url"):
        include("atlas/report.zip", pack_report(data, additions), True)
    for f, raw in additions.items():
        dst = PUBLICATION / f
        if not dst.exists() or dst.read_bytes() != raw:
            save(dst, raw)
    return data, additions


def publish(label, *, verify=True, extra=None):
    with (ROOT / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data, files = snapshot()
        if extra:
            for name, b in extra.items():
                assert name.startswith("atlas/") and ".." not in name
                check_bytes(b)
                files[name] = b
        api = HfApi(endpoint=HUB)
        assert api.whoami()["name"] == "burtenshaw"
        info = api.space_info(SPACE)
        if not info.private or info.sdk != "static":
            raise RuntimeError("Only a private static Space is supported")
        old = Path(
            hf_hub_download(
                SPACE,
                "index.html",
                repo_type="space",
                revision=info.sha,
                cache_dir=ROOT / "cache",
            )
        ).read_text()
        state_file = ROOT / "published.json"
        prior = read(state_file) if state_file.exists() else {}
        managed = prior.get("hashes", {}).get("index.html") == digest(old.encode())
        if (
            old == INDEX
            or managed
            or ("Welcome to your static Space!" in old and "My static Space" in old)
        ):
            # Serve the complete dashboard on the first request. A second navigation
            # can lose the private Space's iframe credentials in some browsers.
            files["index.html"] = files["atlas.html"]
        else:
            raise RuntimeError("Index changed, review before updating the landing page")
        known = prior.get("hashes", {}) if prior.get("commit") == info.sha else {}
        changed = [
            f
            for f in files
            if f not in ("atlas.html", "atlas/snapshot.json", "index.html")
            and digest(files[f]) != known.get(f)
        ]
        final = [
            f for f in ("index.html", "atlas/snapshot.json", "atlas.html") if f in files
        ]
        batches = [changed[i : i + 70] for i in range(0, len(changed), 70)] or [[]]
        batches[-1] += final
        last = info.sha
        for batch in batches:
            commit = api.create_commit(
                repo_type="space",
                repo_id=SPACE,
                parent_commit=last,
                commit_message=label,
                operations=[
                    CommitOperationAdd(path_in_repo=k, path_or_fileobj=files[k])
                    for k in batch
                ],
            )
            last = commit.oid
            known.update({k: digest(files[k]) for k in batch})
            save(state_file, {"commit": last, "hashes": known})
        print(
            "Private Hub commit", last, "changed", len(changed) + len(final), flush=True
        )
        if verify:
            assert api.space_info(SPACE).private
            for f in (
                "index.html",
                "atlas.html",
                "atlas/snapshot.json",
                "atlas/results.md",
                "atlas/dashboard.zip",
            ):
                p = Path(
                    hf_hub_download(
                        SPACE,
                        f,
                        repo_type="space",
                        revision=last,
                        cache_dir=ROOT / "cache",
                    )
                )
                assert digest(p.read_bytes()) == digest(files[f])
            print("Snapshot download verified", DASHBOARD_URL, flush=True)
        return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--publish", metavar="COMMIT_TITLE")
    args = p.parse_args()
    if args.publish:
        publish(args.publish)
    else:
        snapshot()
