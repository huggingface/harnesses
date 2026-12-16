"""Submit one message to an existing local T3 thread and read only its bound reply."""

from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess


T3 = Path.home() / ".t3/bin/t3"
_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:%-]*")
_ACTIVE = {"queued", "preparing", "starting", "running", "waiting"}


def _valid(value):
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _cli(*args, prompt=None):
    keep = ("HOME", "PATH", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL")
    proc = subprocess.run(
        [str(T3), "thread", *args],
        input=prompt,
        stdin=subprocess.DEVNULL if prompt is None else None,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env={k: os.environ[k] for k in keep if k in os.environ},
        timeout=15 if prompt is None else 45,
    )
    if proc.returncode:
        raise OSError("Local T3 operation failed.")
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        raise ValueError("Invalid local T3 response.") from None
    if not isinstance(data, dict):
        raise ValueError("Invalid local T3 response.")
    return data


def preflight(tid, checkpoint):
    """Check the desktop is serving the enrolled thread. A busy thread can queue."""
    if not _valid(tid) or checkpoint.get("binding") != sha256(tid.encode()).hexdigest():
        raise ValueError("Invalid local T3 binding.")
    thread = _cli("show", "--messages", "0", "--json", tid).get("thread")
    pid = thread.get("projectId") if isinstance(thread, dict) else None
    if (
        not isinstance(pid, str)
        or not pid
        or thread.get("threadId") != tid
        or sha256(pid.encode()).hexdigest() != checkpoint.get("project")
        or thread.get("relationshipToParent") not in (None, "fork")
        or any(thread.get(k) is not False for k in ("archived", "snoozed", "settled"))
        or thread.get("readOnly")
        or thread.get("isReadOnly")
    ):
        raise ValueError("The shared T3 thread is unavailable or has changed.")
    return thread


def send(tid, prompt):
    """Never retry a send. Reconcile a lost CLI receipt with find_run instead."""
    if not _valid(tid) or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a local T3 thread and message.")
    receipt = _cli("send", "--json", tid, "-", prompt=prompt)
    if (
        receipt.get("threadId") != tid
        or receipt.get("delivery") not in ("started", "queued")
        or not _valid(receipt.get("runId"))
    ):
        raise ValueError("T3 did not confirm delivery to the shared thread.")
    return receipt["runId"]


@contextmanager
def _snapshot(path):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


def find_run(tid, marker, db_path):
    """Match the first line of the initiating user message, never a quote or steer."""
    if (
        not _valid(tid)
        or not isinstance(marker, str)
        or not marker.strip()
        or any(c in marker for c in "\r\n\0")
    ):
        raise ValueError("Invalid T3 submission marker.")
    with _snapshot(db_path) as db:
        rows = db.execute(
            """
            SELECT r.run_id
            FROM orchestration_v2_projection_runs r
            JOIN orchestration_v2_projection_messages m
              ON m.message_id=json_extract(r.payload_json, '$.userMessageId')
             AND m.thread_id=r.thread_id AND m.run_id=r.run_id
             AND m.role='user' AND m.streaming=0
            WHERE r.thread_id=? AND json_type(m.payload_json, '$.text')='text'
              AND substr(json_extract(m.payload_json, '$.text') || char(10), 1, length(?)+1)
                  = ? || char(10)
            LIMIT 2
            """,
            (tid, marker, marker),
        ).fetchall()
    if len(rows) == 1 and _valid(rows[0][0]):
        return rows[0][0]
    return None


def result(tid, rid, db_path):
    """Read the exact receipt's final answer, never the latest answer in a thread."""
    if not _valid(tid) or not _valid(rid):
        raise ValueError("Invalid local T3 run identity.")
    with _snapshot(db_path) as db:
        identity = tid, rid
        run = db.execute(
            """
            SELECT status, provider FROM orchestration_v2_projection_runs
            WHERE thread_id=? AND run_id=?
            """,
            identity,
        ).fetchone()
        if run is None:
            return "missing", None
        status, provider = run
        if db.execute(
            """
            SELECT 1 FROM orchestration_v2_projection_turn_items
            WHERE thread_id=? AND run_id=? AND type='user_message'
              AND json_extract(payload_json, '$.inputIntent') IN ('steer','promoted_queued_to_steer')
            LIMIT 1
            """,
            identity,
        ).fetchone():
            return "manual", None
        if status in _ACTIVE:
            return "pending", None
        if status in ("interrupted", "cancelled", "rolled_back"):
            return "cancelled", None
        if status != "completed":
            return "failed", None
        # The desktop appends a checkpoint after the final answer. Never search
        # backwards past other activity for a convenient earlier assistant item.
        row = db.execute(
            """
            SELECT i.type, i.status, json_extract(i.payload_json, '$.phase'),
                   json_type(i.payload_json, '$.streaming'),
                   json_extract(i.payload_json, '$.text'), json_extract(m.payload_json, '$.text')
            FROM orchestration_v2_projection_turn_items i
            LEFT JOIN orchestration_v2_projection_messages m
              ON m.message_id=json_extract(i.payload_json,'$.messageId')
             AND m.thread_id=i.thread_id AND m.run_id=i.run_id
             AND m.role='assistant' AND m.streaming=0
            WHERE i.thread_id=? AND i.run_id=? AND i.parent_item_id IS NULL AND i.type!='checkpoint'
            ORDER BY i.ordinal DESC LIMIT 1
            """,
            identity,
        ).fetchone()
    if not row:
        return "failed", None
    kind, state, phase, streaming, inline, body = row
    # Some providers (e.g. Claude) do not set a phase. Require the final
    # assistant message and a matching, completed message projection in all cases.
    if (
        kind != "assistant_message"
        or state != "completed"
        or streaming != "false"
        or not (
            phase == "final_answer"
            or (phase is None and not provider.startswith("codex"))
        )
        or not isinstance(body, str)
        or not body.strip()
        or inline not in (None, "", body)
    ):
        return "failed", None
    return "completed", body
