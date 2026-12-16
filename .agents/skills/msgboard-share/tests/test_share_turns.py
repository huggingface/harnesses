"""Existing-thread delivery using a fake CLI and a standalone T3 projection."""

from hashlib import sha256
import json
import sqlite3
import subprocess
from unittest.mock import Mock

import pytest

from t3_share import turns


@pytest.fixture(autouse=True)
def desktop(monkeypatch, tmp_path):
    cli = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="{}"))
    monkeypatch.setattr(turns, "T3", tmp_path / "fake-t3")
    monkeypatch.setattr(turns.subprocess, "run", cli)
    monkeypatch.setenv("T3CODE_HOME", "/untrusted")
    monkeypatch.setenv("MSGBOARD_TOKEN", "test-token")
    return cli


def receipt(cli, **data):
    cli.return_value.stdout = json.dumps(data)


@pytest.fixture
def checkpoint():
    return dict(
        binding=sha256(b"thread").hexdigest(), project=sha256(b"project").hexdigest()
    )


@pytest.fixture
def thread():
    return dict(
        threadId="thread",
        projectId="project",
        settled=False,
        snoozed=False,
        archived=False,
        relationshipToParent="fork",
        status="running",
    )


def test_busy_mapped_fork_accepts_new_turn(desktop, thread, checkpoint):
    receipt(desktop, thread=thread)
    turns.preflight("thread", checkpoint)
    assert desktop.call_args.args[0] == [
        str(turns.T3),
        "thread",
        "show",
        "--messages",
        "0",
        "--json",
        "thread",
    ]


@pytest.mark.parametrize(
    "mismatch",
    [
        {"threadId": "other"},
        {"projectId": "other"},
        {"settled": True},
        {"snoozed": True},
        {"archived": True},
        {"readOnly": True},
        {"relationshipToParent": "subagent"},
    ],
)
def test_preflight_invalidates_changed_thread(desktop, thread, checkpoint, mismatch):
    receipt(desktop, thread={**thread, **mismatch})
    with pytest.raises(ValueError):
        turns.preflight("thread", checkpoint)
    assert desktop.call_count == 1


@pytest.mark.parametrize("delivery", ["started", "queued"])
def test_send_only_exact_thread_stdin_without_secrets_or_overrides(desktop, delivery):
    receipt(desktop, threadId="thread", runId="run-1", delivery=delivery)
    prompt = "marker\nDo you have news? $(never-run)"
    assert turns.send("thread", prompt) == "run-1"
    assert desktop.call_count == 1
    args, kwargs = desktop.call_args
    assert args == ([str(turns.T3), "thread", "send", "--json", "thread", "-"],)
    assert kwargs["input"] == prompt and not kwargs.get("shell")
    assert set(kwargs["env"]) <= {
        "HOME",
        "PATH",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"threadId": "other"},
        {"delivery": "steered"},
        {"delivery": "started_elsewhere"},
        {"runId": ""},
        {"runId": True},
        {"runId": "not valid"},
    ],
)
def test_send_receipt_rejected_without_retry(desktop, bad):
    receipt(
        desktop, **{**dict(threadId="thread", runId="run", delivery="queued"), **bad}
    )
    with pytest.raises(ValueError):
        turns.send("thread", "marker\nQuestion?")
    assert desktop.call_count == 1


def test_invalid_local_identity_never_calls_cli(desktop, checkpoint):
    with pytest.raises(ValueError):
        turns.preflight("another-thread", checkpoint)
    with pytest.raises(ValueError):
        turns.send("--help", "marker\nQuestion?")
    desktop.assert_not_called()


def test_timeout_or_corrupt_receipt_must_be_reconciled_without_retry(desktop):
    desktop.return_value.stdout = "sensitive"
    with pytest.raises(ValueError, match="Invalid local T3 response"):
        turns.send("thread", "marker\nQuestion?")
    assert desktop.call_count == 1
    desktop.side_effect = subprocess.TimeoutExpired("fake-t3", 45)
    with pytest.raises(subprocess.TimeoutExpired):
        turns.send("thread", "marker\nQuestion?")
    assert desktop.call_count == 2


@pytest.fixture
def projection(tmp_path):
    path = tmp_path / "state #?.sqlite"
    db = sqlite3.connect(path, isolation_level=None)
    db.executescript("""
        CREATE TABLE orchestration_v2_projection_runs (
            thread_id,run_id PRIMARY KEY,status,provider,payload_json);
        CREATE TABLE orchestration_v2_projection_turn_items (
            thread_id,run_id,parent_item_id,ordinal INTEGER PRIMARY KEY,type,status,payload_json);
        CREATE TABLE orchestration_v2_projection_messages (
            thread_id,run_id,message_id PRIMARY KEY,role,streaming,payload_json);
    """)
    for tid, rid in (("thread", "run"), ("thread", "later"), ("other", "different")):
        db.execute(
            """INSERT INTO orchestration_v2_projection_runs
                      VALUES (?,?, 'completed', 'codex', ?)""",
            (tid, rid, json.dumps(dict(userMessageId=f"u-{rid}"))),
        )
        for role, text in (
            ("user", "marker\nBody" if rid == "run" else "new"),
            ("assistant", "Answer" if rid == "run" else "Private"),
        ):
            mid = role[0] + "-" + rid
            db.execute(
                """INSERT INTO orchestration_v2_projection_messages
                          VALUES (?,?,?,?,0,?)""",
                (tid, rid, mid, role, json.dumps(dict(text=text))),
            )
            item = dict(messageId=mid, text="", streaming=False)
            if role == "assistant":
                item["phase"] = "final_answer"
            else:
                item["inputIntent"] = "turn_start"
            db.execute(
                """INSERT INTO orchestration_v2_projection_turn_items
                          VALUES (?,?,NULL,NULL,?,'completed',?)""",
                (tid, rid, role + "_message", json.dumps(item)),
            )
        db.execute(
            """INSERT INTO orchestration_v2_projection_turn_items
                      VALUES (?,?,NULL,NULL,'checkpoint','completed','{}')""",
            (tid, rid),
        )
    try:
        yield db, path
    finally:
        db.close()


def test_recover_owner_first_line_only(projection):
    db, path = projection
    db.execute(
        """UPDATE orchestration_v2_projection_messages SET payload_json=?
                   WHERE message_id IN ('u-different','a-later')""",
        (json.dumps(dict(text="marker\nOther")),),
    )
    db.execute(
        """INSERT INTO orchestration_v2_projection_messages
                  VALUES ('thread','later','steer','user',0,?)""",
        (json.dumps(dict(text="marker\nSteer")),),
    )
    assert turns.find_run("thread", "marker", path) == "run"
    for substring in ("mark", "Marker", "Body", "%", "mark_r"):
        assert turns.find_run("thread", substring, path) is None
    db.execute(
        """UPDATE orchestration_v2_projection_messages SET payload_json=?
                   WHERE message_id='u-later'""",
        (json.dumps(dict(text="marker\nDuplicate")),),
    )
    assert turns.find_run("thread", "marker", path) is None


def test_exact_bound_answer_even_if_another_turn_finished_later(projection):
    db, path = projection
    assert turns.result("thread", "run", path) == ("completed", "Answer")
    assert turns.result("other", "run", path) == ("missing", None)
    assert turns.result("thread", "different", path) == ("missing", None)
    db.execute("""UPDATE orchestration_v2_projection_turn_items
                   SET payload_json=json_set(payload_json,'$.text','Answer')
                   WHERE type='assistant_message' AND run_id='run'""")
    assert turns.result("thread", "run", path) == ("completed", "Answer")


@pytest.mark.parametrize(
    "status,expected",
    [
        ("queued", "pending"),
        ("waiting", "pending"),
        ("preparing", "pending"),
        ("running", "pending"),
        ("failed", "failed"),
        ("cancelled", "cancelled"),
        ("interrupted", "cancelled"),
        ("rolled_back", "cancelled"),
        ("unknown", "failed"),
    ],
)
def test_only_completed_turn_can_return_text(projection, status, expected):
    db, path = projection
    db.execute(
        "UPDATE orchestration_v2_projection_runs SET status=? WHERE run_id='run'",
        (status,),
    )
    assert turns.result("thread", "run", path) == (expected, None)


@pytest.mark.parametrize("intent", ["steer", "promoted_queued_to_steer"])
def test_any_private_steer_blocks_automatic_publication(projection, intent):
    db, path = projection
    db.execute(
        """INSERT INTO orchestration_v2_projection_turn_items
                   VALUES ('thread','run',NULL,NULL,'user_message','completed',?)""",
        (json.dumps(dict(inputIntent=intent)),),
    )
    assert turns.result("thread", "run", path) == ("manual", None)


@pytest.mark.parametrize(
    "change",
    [
        "phase='commentary'",
        "phase='unknown'",
        "streaming=true",
        "inline-mismatch",
        "unlabeled",
        "message-streaming",
        "message-other-run",
        "other-thread",
        "wrong-role",
        "command",
        "partial",
    ],
)
def test_reject_intermediate_mismatched_and_malformed_replies(projection, change):
    db, path = projection
    item = dict(messageId="a-run", phase="final_answer", streaming=False, text="")
    if change in ("phase='commentary'", "phase='unknown'"):
        item["phase"] = change.split("'")[1]
    elif change == "streaming=true":
        item["streaming"] = True
    elif change == "inline-mismatch":
        item["text"] = "other text"
    elif change == "unlabeled":
        del item["phase"]
    elif change == "command":
        db.execute("""INSERT INTO orchestration_v2_projection_turn_items
                      VALUES ('thread','run',NULL,NULL,'command_execution','completed','{}')""")
    elif change == "partial":
        db.execute("""UPDATE orchestration_v2_projection_turn_items SET status='running'
                      WHERE run_id='run' AND type='assistant_message'""")
    else:
        clause = {
            "message-streaming": "streaming=1",
            "message-other-run": "run_id='later'",
            "other-thread": "thread_id='other'",
            "wrong-role": "role='user'",
        }[change]
        db.execute(
            f"UPDATE orchestration_v2_projection_messages SET {clause} WHERE message_id='a-run'"
        )
    db.execute(
        """UPDATE orchestration_v2_projection_turn_items SET payload_json=?
                   WHERE run_id='run' AND type='assistant_message'""",
        (json.dumps(item),),
    )
    assert turns.result("thread", "run", path) == ("failed", None)


def test_unlabeled_claude_answer_is_final_only_at_end_of_turn(projection):
    db, path = projection
    db.execute(
        "UPDATE orchestration_v2_projection_runs SET provider='claudeAgent' WHERE run_id='run'"
    )
    db.execute("""UPDATE orchestration_v2_projection_turn_items
                  SET payload_json=json_remove(payload_json,'$.phase')
                  WHERE run_id='run' AND type='assistant_message'""")
    assert turns.result("thread", "run", path) == ("completed", "Answer")
    db.execute("""INSERT INTO orchestration_v2_projection_turn_items
                  VALUES ('thread','run',NULL,NULL,'assistant_message','completed',
                  '{"phase":"commentary","text":"intermediate"}')""")
    assert turns.result("thread", "run", path) == ("failed", None)
