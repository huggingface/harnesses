"""Pass through the real worker, msgboard server and CLI subprocess with a temporary T3 executable."""

import json

from t3_share import sharing, turns, worker
from test_share_cli import fake_t3, footer
from test_share_observer import THREAD

pytest_plugins = ["test_share_cli"]


def test_busy_thread_roundtrip(call, b, db, tmp_path, monkeypatch):
    con, projection = db
    con.executescript("""
        ALTER TABLE orchestration_v2_projection_runs ADD COLUMN provider TEXT DEFAULT 'codex';
        ALTER TABLE orchestration_v2_projection_runs ADD COLUMN payload_json TEXT DEFAULT '{}';
        ALTER TABLE orchestration_v2_projection_turn_items ADD COLUMN parent_item_id;
        CREATE TABLE orchestration_v2_projection_messages (
            thread_id, run_id, message_id PRIMARY KEY, role, streaming, payload_json);
    """)
    fake = tmp_path / "t3"
    fake_t3(
        fake,
        r'''
import sys, json, sqlite3
from pathlib import Path
assert sys.argv[1]=="thread"
if sys.argv[2]=="show":
    assert sys.argv[3:]==["--messages","0","--json","private-thread"]
    print(json.dumps({"thread":dict(threadId="private-thread",projectId="private-project",
        title="Live evaluation",link="https://app.t3.codes/threads/12345678-0000-4000-8000-0123456789ab/private-thread",
        archived=False,settled=False,snoozed=False,status="running")}))
else:
    assert sys.argv[2:]==["send","--json","private-thread","-"]
    text=sys.stdin.read()
    assert text.startswith("[T3 msgboard reply ") and "How many charts?" in text
    assert "private-command" not in text and "private-reply" not in text
    with sqlite3.connect(Path(__file__).parent/"observer #?.sqlite") as c:
        c.execute("""INSERT INTO orchestration_v2_projection_runs VALUES
                ('private-thread',2,'from-board','queued','codex',?)""",
                (json.dumps(dict(userMessageId="init")),))
        c.execute("""INSERT INTO orchestration_v2_projection_messages
                VALUES('private-thread','from-board','init','user',0,?)""",
                (json.dumps(dict(text=text)),))
    print(json.dumps(dict(threadId="private-thread",delivery="queued",runId="from-board")))
'''
    )
    monkeypatch.setattr(turns, "T3", fake)
    call("start", "--title", "Evaluation", body="Comparing chart exports.")
    (root,) = b.replies()
    question = b.ask("How many charts?", parent=root)
    worker.cycle(wait=0)
    with sharing.locked() as state:
        job = state["jobs"][str(question["id"])]
        assert job["stage"] == "running"
        assert turns.find_run(THREAD, job["marker"], projection) == "from-board"
    worker.cycle(wait=0)
    assert len(b.replies()) == 1
    con.execute("UPDATE orchestration_v2_projection_runs SET status='completed'")
    con.execute("""INSERT INTO orchestration_v2_projection_runs VALUES
                    ('private-thread',3,'unrelated','completed','codex','{}')""")
    for rid, text in (
        ("from-board", "Three charts."),
        ("unrelated", "Unrelated private work."),
    ):
        con.execute(
            """INSERT INTO orchestration_v2_projection_messages
            VALUES('private-thread',?,?,'assistant',0,?)""",
            (rid, rid, json.dumps(dict(text=text))),
        )
        con.execute(
            """INSERT INTO orchestration_v2_projection_turn_items
            VALUES('private-thread',NULL,?,'assistant_message','completed',?,NULL)""",
            (
                rid,
                json.dumps(dict(messageId=rid, streaming=False, phase="final_answer")),
            ),
        )
    worker.cycle(wait=0)
    worker.cycle(wait=0)
    _, reply = b.replies()
    assert reply["body"] == "Three charts.\n\n" + footer(name="Live evaluation")
    assert reply["sender"]["id"] == b.me["id"]
    assert reply["thread_id"] == root["id"] and reply["reply_to"] == question["id"]
    assert not any(m["reactions"] for m in b.messages())
