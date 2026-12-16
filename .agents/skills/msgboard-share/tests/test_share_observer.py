"""One-way sharing of T3 metadata using a throwaway projection with no transcript tables."""

from contextlib import closing
from hashlib import sha256
import json
import re
import sqlite3

import pytest

from t3_share import observer


THREAD = "private-thread"
RUN = "private-run"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "observer #?.sqlite"
    with closing(sqlite3.connect(path, isolation_level=None)) as con:
        con.executescript("""
            CREATE TABLE projection_projects (
                project_id PRIMARY KEY, workspace_root, created_at, deleted_at, archived_at
            );
            CREATE TABLE orchestration_v2_projection_threads (
                thread_id PRIMARY KEY, project_id, created_at, deleted_at, archived_at, payload_json
            );
            CREATE TABLE orchestration_v2_projection_runs (
                thread_id, ordinal, run_id PRIMARY KEY, status
            );
            CREATE TABLE orchestration_v2_projection_turn_items (
                thread_id, ordinal INTEGER PRIMARY KEY, run_id, type, status, payload_json
            );
            INSERT INTO orchestration_v2_projection_threads VALUES
                ('private-thread','private-project','creation',NULL,NULL,'{}'),
                ('other','private-project','creation',NULL,NULL,'{}');
        """)
        for pid in ("private-project", "other"):
            con.execute(
                "INSERT INTO projection_projects VALUES (?,?,'created',NULL,NULL)",
                (pid, str(tmp_path)),
            )
        yield con, path


def run(db, status="running", *, ordinal=1, rid=RUN, tid=THREAD):
    db[0].execute(
        "INSERT OR REPLACE INTO orchestration_v2_projection_runs VALUES(?,?,?,?)",
        (tid, ordinal, rid, status),
    )


def item(db, kind="todo_list", status="running", *, rid=RUN, tid=THREAD, **payload):
    db[0].execute(
        "INSERT INTO orchestration_v2_projection_turn_items VALUES(?,NULL,?,?,?,?)",
        (tid, rid, kind, status, json.dumps({"text": "private-text", **payload})),
    )


def plan(db, done, total, **kwargs):
    item(
        db,
        steps=[
            {"status": "completed" if i < done else "pending", "text": "private-plan"}
            for i in range(total)
        ],
        **kwargs,
    )


def poll(db, previous=None):
    state, msg = observer.observe(THREAD, previous, db[1])
    wire = json.dumps([state, msg])
    assert "private-" not in wire and str(db[1].parent) not in wire
    assert state["binding"] == sha256(THREAD.encode()).hexdigest()
    assert state["project"] == sha256(b"private-project").hexdigest()
    if msg:
        assert set(msg) == {"key", "kind", "body"}
        assert re.fullmatch("[0-9a-f]{40}", msg["key"])
    return json.loads(wire)


def test_empty_then_historical_then_future_runs(db):
    empty, msg = poll(db)
    assert empty["status"] == "idle" and msg is None
    assert poll(db, empty) == [empty, None]
    run(db, "failed")
    run(db, "completed", ordinal=4, rid="private-next")
    run(db, "running", tid="other", ordinal=120, rid="private-other")
    snapshot, msg = poll(db)
    assert snapshot["ordinal"] == 4 and not msg
    assert poll(db, snapshot) == [snapshot, None]
    run(db, "completed", ordinal=5, rid="private-after")
    run(db, "failed", ordinal=6, rid="private-after2")
    first, msg1 = poll(db, snapshot)
    assert msg1["kind"] == "completed" and first["ordinal"] == 5
    assert poll(db, snapshot) == [first, msg1]
    second, msg2 = poll(db, first)
    assert msg2["kind"] == "failed" and second["ordinal"] == 6 and msg1["key"] != msg2["key"]
    assert poll(db, second) == [second, None]


def test_progress_is_scoped_throttled_and_retry_stable(db, monkeypatch):
    clock = [1000]
    monkeypatch.setattr(observer.time, "time", lambda: clock[0])
    run(db)
    plan(db, 2, 4, tid="other")
    plan(db, 2, 4, rid="other")
    item(db, "command_execution", command="private-command")
    item(db, "assistant_message", text="private-reply")
    before = db[1].read_bytes()
    base, msg = poll(db)
    assert msg is None and poll(db, base) == [base, None]
    assert db[1].read_bytes() == before
    plan(db, 0, 4)
    assert poll(db, base) == [base, None]
    plan(db, 1, 4)
    first, notice = poll(db, base)
    assert notice["kind"] == "progress" and "1 of 4" in notice["body"]
    assert poll(db, base) == [first, notice]
    plan(db, 2, 4)
    assert poll(db, first) == [first, None]
    clock[0] += 121
    later, new = poll(db, first)
    assert "2 of 4" in new["body"] and notice["key"] != new["key"]
    plan(db, 4, 4, status="completed")
    run(db, "completed")
    final, msg = poll(db, later)
    assert msg["kind"] == "completed" and "4 of 4" in msg["body"]
    assert poll(db, final) == [final, None]


@pytest.mark.parametrize(
    "kind", ["approval_request", "secret_request", "user_input_request", "link_request"]
)
def test_pending_input_does_not_relay_request_text(db, kind):
    run(db)
    base, _ = poll(db)
    item(db, kind, "waiting", tid="other", question="private-other")
    assert poll(db, base) == [base, None]
    item(db, kind, "waiting", question="private-question")
    blocked, msg = poll(db, base)
    assert msg["kind"] == "blocked" and "owner" in msg["body"]
    assert poll(db, blocked) == [blocked, None]
    db[0].execute("UPDATE orchestration_v2_projection_turn_items SET status='completed'")
    item(db, kind, "pending", question="private-question-two")
    _, next_msg = poll(db, blocked)
    assert next_msg["kind"] == "blocked" and next_msg["key"] != msg["key"]


def test_wait_is_announced_once_as_projections_catch_up(db):
    run(db, "waiting")
    base, _ = poll(db)
    blocked, msg = poll(db, base)
    assert msg["kind"] == "blocked"
    item(db, "user_input_request", "pending")
    updated, msg = poll(db, blocked)
    assert msg is None
    db[0].execute("UPDATE orchestration_v2_projection_turn_items SET status='completed'")
    assert poll(db, updated) == [updated, None]
    run(db, "completed")
    plan(db, 2, 3)
    _, msg = poll(db, updated)
    assert "2 of 3" in msg["body"] and "handoff" in msg["body"]


def test_preexisting_queue_finished_between_polls(db):
    run(db)
    run(db, "queued", ordinal=2, rid="private-queued")
    run(db, "cancelled", ordinal=3, rid="private-cancelled")
    base, _ = poll(db)
    run(db, "completed")
    run(db, "completed", ordinal=2, rid="private-queued")
    run(db, "completed", ordinal=4, rid="private-new")
    for ordinal in (1, 2, 4):
        base, msg = poll(db, base)
        assert base["ordinal"] == ordinal and msg["kind"] == "completed"
    assert poll(db, base) == [base, None]


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        ("failed", "failed"),
        ("cancelled", "cancelled"),
        ("interrupted", "cancelled"),
        ("rolled_back", "cancelled"),
        ("completed", "completed"),
    ],
)
def test_watch_current_despite_queued_run_and_skip_old_terminals(db, status, kind):
    run(db)
    run(db, "cancelled", ordinal=2, rid="private-cancelled-before-sharing")
    run(db, "queued", ordinal=3, rid="private-queued")
    base, msg = poll(db)
    assert base["ordinal"] == 1 and not msg
    run(db, status)
    terminal, msg = poll(db, base)
    assert terminal["ordinal"] == 1 and msg["kind"] == kind
    queued, msg = poll(db, terminal)
    assert msg is None and queued["ordinal"] == 3
    run(db, "waiting", ordinal=3, rid="private-queued")
    _, msg = poll(db, queued)
    assert msg["kind"] == "blocked"


@pytest.mark.parametrize(
    "payload",
    [
        dict(settledAt="now"),
        dict(archivedAt="now"),
        dict(snoozedUntil="2999-01-01"),
        dict(snoozedUntil="malformed"),
        dict(lineage={"relationshipToParent": "subagent"}),
    ],
)
def test_hidden_threads_stop_observation(db, payload):
    base, _ = poll(db)
    db[0].execute(
        "UPDATE orchestration_v2_projection_threads SET payload_json=?", (json.dumps(payload),)
    )
    for previous in (None, base):
        with pytest.raises(observer.IneligibleThread):
            poll(db, previous)


@pytest.mark.parametrize(
    "change",
    [
        "DELETE FROM projection_projects",
        "UPDATE projection_projects SET archived_at='now'",
        "UPDATE projection_projects SET created_at='different'",
        "UPDATE projection_projects SET workspace_root='/nonexistent'",
        "UPDATE orchestration_v2_projection_threads SET project_id='other'",
        "UPDATE orchestration_v2_projection_threads SET deleted_at='now'",
        "UPDATE orchestration_v2_projection_threads SET archived_at='now'",
        "UPDATE orchestration_v2_projection_threads SET created_at='different'",
        "UPDATE orchestration_v2_projection_runs SET run_id='replacement'",
        "DELETE FROM orchestration_v2_projection_runs",
    ],
)
def test_revalidate_binding_before_returning_any_update(db, change):
    run(db)
    state, _ = poll(db)
    db[0].execute(change)
    with pytest.raises(observer.IneligibleThread):
        poll(db, state)


def test_exact_thread_id_non_creation_and_prior_copy(db, tmp_path):
    state, _ = poll(db)
    for tid, prev in [
        ("other", state),
        ("private-%", None),
        ("other' OR 1=1 --", None),
        ("", None),
        (THREAD, {}),
        (THREAD, dict(state, ordinal=-1)),
    ]:
        with pytest.raises(observer.IneligibleThread):
            observer.observe(tid, prev, db[1])
    path = tmp_path / "absent.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        observer.observe(THREAD, db_path=path)
    assert not path.exists()
