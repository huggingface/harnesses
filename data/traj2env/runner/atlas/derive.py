"""Build a reference continuation only when a graded failure has no repair.

The recorded agent trajectory and score are left intact. Only a separate,
attributed copy includes the pinned reference repair and its observed check.
"""

from __future__ import annotations

import fcntl
import sys

from .convert import ATIF, candidates, convert, scan_trajectory
from .execution import Execution
from .recover import restore
from .spec import ENVS, RUNS, digest, now, read, save, source_path


def add_reference(eid):
    seed, _ = eid.split("--")
    src = RUNS / eid
    out = ENVS / eid
    out.mkdir(parents=True, exist_ok=True)
    trial = read(src / "record.json")
    original = src / "trajectory.json"
    trace = read(original)
    if (
        trial["stage"] != "generation"
        or trial["status"] != "done"
        or trial["reward"] != 0
    ):
        raise ValueError(
            "Reference continuations require an unsolved, graded generation"
        )
    if not (
        scan_trajectory(original) == (True, "clean") and not candidates(original)[1]
    ):
        raise ValueError("Expected a clean trace without a direct repair")
    if digest(trace) != trial["trace_sha256"]:
        raise ValueError("The agent trace changed")
    verdict = read(src / "verifier.json")
    if (
        verdict["reward"] != 0
        or verdict["evaluation_status"] != "graded"
        or verdict["project_sha256"] != trial["final_sha256"]
    ):
        raise ValueError("The separate verifier record is inconsistent")
    last = trace["steps"][-1]
    if last["extra"]["origin"] != "submission_check" or last["extra"]["exit_code"] == 0:
        raise ValueError("Missing an observed failing submission check")
    executor = Execution(seed + "--original", out / "reference")
    env = restore(trace, executor)
    before = env.files
    if digest(before) != trial["final_sha256"]:
        raise ValueError("Replay failed to reproduce the final submission")
    _, (oracle,) = candidates(source_path(seed))
    after = oracle.files_at_success
    executor.check_files(after)
    changed = [p for p in sorted(before) if before[p] != after[p]]
    if not changed or not set(changed) <= executor.starter.editable:
        raise ValueError("Invalid reference repair")
    sid = "reference-" + trace["session_id"]
    env._state.episode_id = sid
    env.agent = {"name": "atlas-reference-continuation", "version": "1"}
    for p in changed:
        env._files[p] = after[p]
        env._record(
            "Write",
            {"file_path": p, "content": after[p]},
            "Restored from pinned reference",
            origin="reference_completion",
            reference_source=source_path(seed).name,
        )
    rc, _ = env._check("reference_completion")
    if rc:
        raise RuntimeError("Pinned reference unexpectedly failed")
    continued = env.atif()
    n = len(trace["steps"])
    if continued["steps"][:n] != trace["steps"]:
        raise ValueError("Changed agent prefix")
    extra = continued["extra"]
    extra.update(
        provenance="Agent prefix followed by deterministic pinned reference source edits and a real offline check. No additional model calls or credit.",
        agent_prefix_steps=n,
        agent_prefix_sha256=digest(trace),
        agent_prefix_id=trace["session_id"],
        agent_prefix_identity=trace["agent"],
        agent_reward=0,
        source_ref=sid,
        reference_sha256=digest(source_path(seed).read_bytes()),
    )
    ATIF.model_validate(continued)
    temp = out / "reference" / "candidate.json"
    save(temp, continued)
    if scan_trajectory(temp) != (True, "clean"):
        raise ValueError("Continuation failed ATIF gate")
    _, (repair,) = candidates(temp)
    if (
        repair.failing_run.step_id != last["step_id"]
        or repair.files_at_failure != before
        or repair.files_at_success != after
    ):
        raise ValueError("Reconstructed candidate differs from observed states")
    temp.replace(out / "continuation.json")


def derive(eid):
    out = ENVS / eid
    out.mkdir(parents=True, exist_ok=True)
    with (out / "derive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = convert(eid)
        if result["status"] == "skipped" and result["reason"] == "no_repair":
            save(out / "direct-rejection.json", result)
            add_reference(eid)
            (out / "record.json").unlink()
            result = convert(eid)
        return result


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(now(), arg, "start", flush=True)
        r = derive(arg)
        print(
            now(),
            arg,
            r["status"],
            r.get("reason"),
            r.get("provenance"),
            r.get("elapsed_s"),
            flush=True,
        )
