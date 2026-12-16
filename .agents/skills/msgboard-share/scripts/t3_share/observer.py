"""Report progress from read-only T3 metadata using only fixed phrases and counts."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
import time

_ACTIVE = ("queued", "preparing", "starting", "running", "waiting")
_TERMINAL = {
    "completed": ("completed", "T3 finished this turn."),
    "failed": ("failed", "The T3 turn failed. The owner can review the error and share a handoff."),
    "cancelled": ("cancelled", "The T3 turn was cancelled."),
    "interrupted": ("cancelled", "The T3 turn was interrupted."),
    "rolled_back": ("cancelled", "The T3 turn was rolled back."),
}
_PROGRESS_GAP = 120

# No titles, transcript tables, question text, commands or plan descriptions.
_THREAD = """
    SELECT t.project_id, p.workspace_root, t.created_at, p.created_at
    FROM orchestration_v2_projection_threads AS t
    JOIN projection_projects AS p ON p.project_id=t.project_id
    WHERE t.thread_id=? AND t.deleted_at IS NULL AND t.archived_at IS NULL
      AND p.deleted_at IS NULL AND p.archived_at IS NULL
      AND json_extract(t.payload_json, '$.archivedAt') IS NULL
      AND json_extract(t.payload_json, '$.settledAt') IS NULL
      AND (json_extract(t.payload_json, '$.snoozedUntil') IS NULL OR
           julianday(json_extract(t.payload_json, '$.snoozedUntil')) <= julianday('now'))
      AND coalesce(json_extract(t.payload_json, '$.lineage.relationshipToParent'), '') IN ('', 'fork')
"""
_RUN = """
    SELECT ordinal, run_id, status FROM orchestration_v2_projection_runs WHERE thread_id=?
"""
_WAITING = """
    SELECT min(ordinal) FROM orchestration_v2_projection_turn_items
    WHERE thread_id=? AND run_id=? AND status IN ('pending', 'waiting')
      AND type IN ('user_input_request','approval_request','secret_request','link_request')
"""
_PLAN = """
    SELECT count(*) FILTER (WHERE
                 CASE WHEN step.type='object' THEN json_extract(step.value,'$.status') END='completed'),
           count(*)
    FROM json_each((
        SELECT CASE WHEN json_type(payload_json, '$.steps')='array'
                    THEN json_extract(payload_json, '$.steps') END
        FROM orchestration_v2_projection_turn_items
        WHERE thread_id=? AND run_id=? AND type='todo_list' AND status!='cancelled'
        ORDER BY ordinal DESC LIMIT 1
    )) AS step
"""


class IneligibleThread(ValueError):
    """Stop observing this share until the owner explicitly re-enrolls it."""


def _digest(*parts):
    return sha256("\0".join(str(p) for p in parts).encode()).hexdigest()


def _binding(db, tid):
    row = db.execute(_THREAD, (tid,)).fetchone()
    if not row:
        raise IneligibleThread("Thread or project is unavailable for sharing.")
    pid, root, thread_created, project_created = row
    if not isinstance(root, str) or not root:
        raise IneligibleThread("Project workspace is unavailable.")
    path = Path(root)
    if not path.is_absolute() or not path.is_dir() or path.resolve() == Path("/"):
        raise IneligibleThread("Project workspace is unavailable.")
    return dict(
        binding=_digest(tid),
        project=_digest(pid),
        source=_digest(path.resolve(), thread_created, project_created),
    )


def _next_run(db, tid, previous):
    if previous is None:
        # A newer queued or cancelled turn must not hide a currently running turn.
        latest = db.execute(_RUN + " ORDER BY ordinal DESC LIMIT 1", (tid,)).fetchone()
        active = db.execute(
            _RUN + " AND status IN (?,?,?,?,?) ORDER BY ordinal", (tid, *_ACTIVE)
        ).fetchall()
        if not active:
            return latest, {}
        return active[0], {
            "baseline": latest[0],
            "pending": [[ordinal, _digest(rid)] for ordinal, rid, _ in active[1:]],
        }
    ordinal = previous.get("ordinal")
    if type(ordinal) is not int or ordinal < 0:
        raise IneligibleThread("Invalid observation cursor.")
    expected = previous.get("run")
    cursor = {}
    if previous.get("status") not in _ACTIVE:
        if previous.get("status") not in (*_TERMINAL, "idle"):
            raise IneligibleThread("Invalid observation state.")
        pending = previous.get("pending")
        if not pending:
            # Skip all turns that were already terminal when sharing began.
            after = max(ordinal, previous.get("baseline", 0))
            return db.execute(
                _RUN + " AND ordinal>? ORDER BY ordinal LIMIT 1", (tid, after)
            ).fetchone(), {}
        ordinal, expected = pending[0]
        cursor = {"pending": pending[1:], "baseline": previous["baseline"]}
    row = db.execute(_RUN + " AND ordinal=?", (tid, ordinal)).fetchone()
    if not row or expected != _digest(row[1]):
        raise IneligibleThread("The tracked run changed.")
    return row, cursor


def observe(tid, previous=None, db_path=None):
    """Return (JSON checkpoint, optional notice). Save the checkpoint after delivery succeeds.

    Initial enrollment baselines earlier turns without publishing. Subsequent polls consume
    at most one turn each, so a busy thread can drain while preserving ordered updates.
    An invalidated thread raises IneligibleThread. Retry transient SQLite errors later.
    """
    if not isinstance(tid, str) or not tid.strip():
        raise IneligibleThread("A local thread is required.")
    path = Path(db_path) if db_path is not None else Path.home() / ".t3/userdata/statev2.sqlite"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        binding = _binding(db, tid)
        if previous is not None and (
            not isinstance(previous, dict) or any(previous.get(k) != v for k, v in binding.items())
        ):
            raise IneligibleThread("Thread or project binding changed.")
        row, cursor = _next_run(db, tid, previous)
        if not row:
            return (dict(previous) if previous else dict(**binding, ordinal=0, status="idle")), None
        ordinal, rid, status = row
        if status not in _ACTIVE and status not in _TERMINAL:
            raise IneligibleThread("Unsupported T3 run status.")
        same = previous is not None and previous["ordinal"] == ordinal
        state = (
            dict(previous)
            if same
            else dict(**binding, **cursor, ordinal=ordinal, run=_digest(rid), done=0, last=0)
        )
        state["status"] = status

        def notice(kind, body, marker=""):
            key = _digest(tid, rid, kind, marker)[:40]
            return state, dict(key=key, kind=kind, body=body)

        if status in _TERMINAL:
            if previous is None:
                return state, None
            kind, body = _TERMINAL[status]
            if status == "completed":
                done, total = db.execute(_PLAN, (tid, rid)).fetchone()
                if total:
                    body += f" T3 marked {done} of {total} steps complete."
                if done < total:
                    body += " Ask the owner for a handoff on the remaining steps."
            return notice(kind, body)
        if previous is None or status == "queued":
            return state, None
        waiting = db.execute(_WAITING, (tid, rid)).fetchone()[0]
        if waiting is not None or status == "waiting":
            # Run and item projections may arrive on separate polls for one question.
            last = state.get("blocked")
            marker = waiting if waiting is not None else 0
            if last is not None and (last == marker or marker == 0):
                return state, None
            state["blocked"] = marker
            if last == 0:
                return state, None
            return notice("blocked", "T3 is waiting for input from the owner.", marker)
        state.pop("blocked", None)
        done, total = db.execute(_PLAN, (tid, rid)).fetchone()
        now = int(time.time())
        if done > state["done"] and done < total and now - state["last"] >= _PROGRESS_GAP:
            state.update(done=done, last=now)
            return notice("progress", f"{done} of {total} planned steps marked complete.", done)
        return state, None
