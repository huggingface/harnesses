"""Finish an interrupted grading step without giving a solver another turn."""

import fcntl

from repo2rlenv.pipelines.trajectory.families.repair import relative_to

from .convert import ATIF, Trajectory
from .episode import RepairEnv, State
from .execution import Execution
from .spec import RUNS, digest, now, read, save


def ending(trace, default):
    for step in reversed(trace["steps"]):
        if any(c["function_name"] == "submit" for c in step.get("tool_calls", [])):
            origin = step["extra"]["origin"]
            return "submitted" if origin == "agent_tool" else origin
    return default


def exact_files(trace, starter):
    """Require both direct application of the normalized writes and ATIF replay to agree."""
    ATIF.model_validate(trace)
    if trace["extra"]["starter_sha256"] != starter.fingerprint:
        raise ValueError("Wrong starter")
    files = dict(starter.files)
    for event in trace["steps"]:
        if event.get("extra", {}).get("origin") != "agent_tool":
            continue
        for call in event.get("tool_calls", []):
            if call["function_name"] == "Write":
                args = call["arguments"]
                if args["file_path"] not in starter.editable:
                    raise ValueError("Non-source edit")
                files[args["file_path"]] = args["content"]
    _, replay = Trajectory(trace).replay()
    if files != relative_to(starter.root, replay.files):
        raise ValueError("Replay and recorded writes disagree")
    return files


def restore(trace, executor):
    files = exact_files(trace, executor.starter)
    env = RepairEnv(executor.starter, trace["agent"], executor.check, executor.grade)
    env._files = files
    env._events = list(trace["steps"])
    calls = sum("action" in event.get("extra", {}) for event in env._events)
    env._state = State(episode_id=trace["session_id"], step_count=calls)
    env.done = False
    return env


def terminal_case(out, meta):
    """An OpenCode repeat guard is part of the harness, with no provider failure."""
    import json

    if (
        meta.get("error") != "harness error event"
        or meta.get("proxy_errors")
        or not meta.get("tool_calls")
    ):
        return None
    log = out / "native" / "harness.jsonl"
    if not log.is_file():
        return None
    errors = []
    with log.open() as f:
        for line in f:
            event = json.loads(line)
            if event.get("type") == "error":
                errors.append(event.get("error", {}).get("data", {}).get("message", ""))
    if errors and all(
        '"permission":"doom_loop"' in m
        and "prevents you from using this specific tool call" in m
        for m in errors
    ):
        return "opencode_repeat_guard"
    return None


def recover(rid):
    out = RUNS / rid
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        row = read(out / "record.json")
        if row["status"] == "done":
            return row
        meta = read(out / "harness.json")
        reason = terminal_case(out, meta)
        if not reason or row["status"] != "failed":
            raise ValueError("Only known harness terminations are recoverable here")
        trace = read(out / "incomplete.json")
        executor = Execution(row["env"], out)
        if (out / "checks.json").is_file():
            executor.results = read(out / "checks.json")
        env = restore(trace, executor)
        if ending(trace, None):
            raise ValueError("Has an existing submission")
        env.finish(reason=reason)
        complete = env.atif()
        if complete["steps"][: len(trace["steps"])] != trace["steps"]:
            raise ValueError("Record changed")
        save(out / "trajectory.json", complete)
        save(out / "before-grading.json", row)
        row.update(
            status="done",
            reason=None,
            termination=reason,
            completed_at=now(),
            reward=env.reward,
            tool_calls=meta["tool_calls"],
            start_sha256=executor.starter.fingerprint,
            final_sha256=digest(env.files),
            trace_sha256=digest(complete),
            harness_ended_at=row["completed_at"],
        )
        save(out / "record.json", row)
        (out / "active-trajectory.json").unlink(missing_ok=True)
        return row


if __name__ == "__main__":
    import sys

    for rid in sys.argv[1:]:
        row = recover(rid)
        print(rid, row["termination"], row["reward"], flush=True)
