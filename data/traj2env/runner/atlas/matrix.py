"""Run explicitly selected trials. Fresh session and Docker verifier per episode."""

from __future__ import annotations

import fcntl
import os
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from .episode import ProjectAction, RepairEnv
from .execution import Execution
from .harness import run_agent
from .meter import rates, totals
from .proxy import ModelProxy
from .recover import ending, terminal_case
from .spec import (
    CELLS,
    HARNESSES,
    RUNS,
    SEEDS,
    digest,
    now,
    read,
    save,
)


def token_for_run():
    from huggingface_hub import get_token

    token = get_token()
    if not token:
        raise RuntimeError("A scoped Hub login is needed for inference")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(name, None)
    return token


def run_one(rid, token, providers, *, retry=False, evolved=False):
    parts = rid.split("--by--")
    if len(parts) > 2:
        raise ValueError("malformed trial")
    seed, author = parts[0].split("--")
    if seed not in SEEDS:
        raise ValueError("Unknown seed")
    evaluation = len(parts) == 2
    cell = parts[1] if evaluation else author
    harness, model = CELLS[cell]
    run_root, execution = RUNS, Execution
    if evolved:
        from .evolution.plan import TRIALS, parse
        from .evolution.runtime import ChildExecution

        if not evaluation:
            raise ValueError("Evolved trials must be evaluations")
        parse(parts[0])
        run_root, execution = TRIALS, ChildExecution
    elif evaluation and author != "original" and author not in CELLS:
        raise ValueError("Unknown generator")
    eid = parts[0] if evaluation else seed + "--original"
    out = run_root / rid
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    status_path = out / "record.json"
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status_path.exists():
            prev = read(status_path)
            if prev["status"] == "done" or not retry:
                return prev
            if prev["status"] not in ("failed", "running"):
                return prev
            archive = out / ("attempt-" + str(prev.get("attempt", 1)))
            archive.mkdir(exist_ok=True)
            for f in list(out.iterdir()):
                if f.name != "run.lock" and not f.name.startswith("attempt-"):
                    shutil.move(str(f), str(archive / f.name))
            attempt = prev.get("attempt", 1) + 1
        else:
            attempt = 1
        started = time.monotonic()
        row = {
            "id": rid,
            "seed": seed,
            "cell": cell,
            "env": eid,
            "stage": "evaluation" if evaluation else "generation",
            "status": "running",
            "started_at": now(),
            "attempt": attempt,
        }
        save(status_path, row)

        def finish(status, reason=None, **more):
            m = totals(rid)
            row.update(
                status=status,
                reason=reason,
                completed_at=now(),
                elapsed_s=round(time.monotonic() - started, 2),
                cost_usd=m.pop("spent_usd"),
                **m,
                **more,
            )
            save(status_path, row)
            if evolved and status == "done":
                from .evolution.journal import archive

                try:
                    archive(out)
                except OSError:
                    # An archive failure must never turn a valid score into a retry.
                    # Retain this completed record via the verified full checkpoint.
                    from .checkpoint import backup

                    print("Archive copy failed, checkpointing", rid, flush=True)
                    backup()
            print(
                now(),
                rid,
                status,
                "score",
                row.get("reward"),
                "usd",
                round(row["cost_usd"], 6),
                "s",
                row["elapsed_s"],
                reason or "",
                flush=True,
            )
            return row

        try:
            executor = execution(eid, out)
            env = RepairEnv(
                executor.starter,
                {"name": harness, "version": HARNESSES[harness], "model_name": model},
                executor.check,
                executor.grade,
            )
            identity = [rid, attempt, row["started_at"]] if evolved else [rid, attempt]
            initial = env.reset(episode_id=digest(identity)[:18] + "-" + rid)
            done = threading.Event()

            def action(args):
                fb = env.step(ProjectAction.model_validate(args))
                if fb.done:
                    done.set()
                save(out / "active-trajectory.json", env.atif())
                return {"ok": fb.ok, "output": fb.output, "done": fb.done}

            with ModelProxy(rid, model, providers[model], token, done) as proxy:
                meta = run_agent(
                    harness,
                    model,
                    initial.output,
                    proxy.url,
                    proxy.key,
                    action,
                    out / "native",
                    timeout=900,
                )
            meta.update(
                proxy_errors=proxy.errors,
                proxy_requests=proxy.calls,
                postsubmit_local_acks=proxy.final_acks,
                elapsed_provider_s=round(sum(proxy.times), 3),
            )
            save(out / "harness.json", meta)
            terminal = (
                terminal_case(out, meta)
                if meta["status"] == "infrastructure_error"
                else None
            )
            if (
                meta["status"] == "infrastructure_error"
                and "model_turn_limit" not in proxy.errors
                and not terminal
            ):
                save(out / "incomplete.json", env.atif())
                return finish("failed", ",".join(proxy.errors[-3:]) or meta["error"])
            if meta["status"] == "timeout" and not env.done and proxy.errors:
                return finish("failed", "provider error before timeout")
            if not env.done:
                env.finish(
                    reason="model_turn_limit"
                    if "model_turn_limit" in proxy.errors
                    else (terminal or meta["status"])
                )
            if env.reward is None:
                raise RuntimeError("No verifier result")
            trace = env.atif()
            save(out / "trajectory.json", trace)
            (out / "active-trajectory.json").unlink(missing_ok=True)
            if not evaluation and env.reward == 0:
                row["conversion_note"] = "Inspect trace for intermediate repairs"
            return finish(
                "done",
                reward=env.reward,
                tool_calls=meta["tool_calls"],
                termination=ending(trace, meta["status"]),
                start_sha256=executor.starter.fingerprint,
                final_sha256=digest(env.files),
                trace_sha256=digest(trace),
            )
        except Exception as exc:  # noqa: BLE001 - isolate a failed trial from the other workers
            import re

            detail = re.sub(
                r"(?:hf_|fbt_|sk-|Bearer )[A-Za-z0-9_./+=-]{8,}",
                "[redacted]",
                traceback.format_exc().replace(token, "[redacted]"),
            )
            save(out / "exception.txt", detail.encode())
            if row["status"] == "done":
                raise
            if evolved:
                print(
                    now(),
                    rid,
                    type(exc).__name__,
                    "at",
                    [
                        (os.path.basename(x.filename), x.lineno)
                        for x in traceback.extract_tb(exc.__traceback__)[-4:]
                    ],
                    flush=True,
                )
            return finish("failed", type(exc).__name__)


def launch(ids, workers=2, retry=False, *, evolved=False):
    token = token_for_run()
    providers = rates()
    print("Selected", len(ids), "runs at", now(), "workers", workers, flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(
                run_one, rid, token, providers, retry=retry, evolved=evolved
            ): rid
            for rid in ids
        }
        for f in as_completed(futures):
            r = f.result()
            if r["status"] == "failed" and any(
                k in r.get("reason", "")
                for k in ["401", "402", "403", "budget_limit", "credential_blocked"]
            ):
                for other in futures:
                    other.cancel()
                raise RuntimeError(
                    "Authorization or budget failure, stopping submissions"
                )
    print("Total", totals(), flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--retry", action="store_true")
    a = p.parse_args()
    launch(a.runs, a.workers, a.retry)
