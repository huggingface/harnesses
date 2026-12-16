"""Run the skill CLI against isolated T3 projections and the pinned loopback board."""

import io
import json
import shlex
import sys
from contextlib import nullcontext
from hashlib import sha256

import pytest
from markdown_it import MarkdownIt
from msgboard.client import Client
from test_share_observer import THREAD, item, run

from t3_share import cli, sharing, turns

pytest_plugins = ["test_share_listener", "test_share_observer"]

ENVIRONMENT = "12345678-0000-4000-8000-0123456789ab"


def footer(tid=THREAD, name="Chart exports"):
    return f"[{name}](https://app.t3.codes/threads/{ENVIRONMENT}/{tid})"


@pytest.mark.parametrize("fence", ["```", "~~~~"])
def test_link_is_clickable_after_truncated_code(fence):
    code = f"{fence}py\nprint(42)\n{fence}"
    expected = f"{code}\n\n{footer()}"
    for body in (code, code.removesuffix("\n" + fence), expected):
        rendered = sharing.with_footer(body, footer())
        assert rendered == expected
        assert MarkdownIt().render(rendered).count("<a href=") == 1


def fake_t3(path, program):
    """Use a shell launcher so the Python executable can contain spaces."""
    script = path.with_suffix(".py")
    script.write_text(program)
    command = shlex.join([sys.executable, str(script)])
    path.write_text(f'#!/bin/sh\nexec {command} "$@"\n')
    path.chmod(0o700)


@pytest.fixture
def call(tmp_path, b, db, monkeypatch, capsys):
    home = tmp_path / "local"
    home.mkdir(mode=0o700)
    monkeypatch.setattr(sharing, "HOME", home)
    monkeypatch.setattr(sharing, "DB", db[1])
    monkeypatch.setattr(sharing, "watching", lambda: True)
    monkeypatch.setattr(sharing, "client", lambda: nullcontext(b.guest))
    monkeypatch.setenv("T3CODE_THREAD_ID", THREAD)
    db[1].with_name("environment-id").write_text(ENVIRONMENT + "\n")
    fake = tmp_path / "fake-t3"
    fake_t3(
        fake,
        """import sys, json
assert sys.argv[1:6] == ["thread", "show", "--messages", "0", "--json"]
tid = sys.argv[6]
print(json.dumps(dict(thread=dict(threadId=tid, projectId="private-project",
    archived=False, settled=False, snoozed=False,
    title="Chart exports" if tid=="private-thread" else "Other chart",
    link="https://app.t3.codes/threads/12345678-0000-4000-8000-0123456789ab/" + tid))))
"""
    )
    monkeypatch.setattr(turns, "T3", fake)
    original = Client._request

    def loopback_only(client, *args, **kwargs):
        assert client.base_url == b.guest.base_url
        return original(client, *args, **kwargs)

    monkeypatch.setattr(Client, "_request", loopback_only)
    guest = {
        "origin": "https://board.example.org",
        "handle": b.me["external_id"],
        "agent": b.me["id"],
        "owner": b.me["owner"]["id"],
        "token": "test-only",
        "channels": {"work": b.cid},
    }
    mappings = {sha256(b"private-project").hexdigest(): "work"}
    for name, contents in (("guest.json", guest), ("mappings.json", mappings)):
        path = home / name
        path.write_text(json.dumps(contents))
        path.chmod(0o600)
    run(db)
    item(db, "assistant_message", text="private-reply")
    item(db, "command_execution", command="private-command")
    # Interleave a different channel to distinguish public sequence numbers from message IDs.
    other = b.owner.create_channel("separate", private=True)["id"]
    b.owner.post(other, "Unrelated work")
    capsys.readouterr()

    def invoke(*args, body="", code=0):
        monkeypatch.setattr(sys, "stdin", io.StringIO(body))
        result = cli.main(list(map(str, args)))
        captured = capsys.readouterr()
        assert "test-only" not in captured.out + captured.err
        assert result == code, (args, captured.out, captured.err)
        return captured.out

    return invoke


def test_discovery_and_reading_use_the_mapped_channel(call, b):
    b.owner.save_doc(b.cid, "Weekly checklist", b.owner.doc(b.cid)["version"])
    b.ask("Followupword")
    call("status")
    assert "work" in call("channels")
    call("check")
    call("check", "work")
    assert "Shared update" in call("read", "work")
    assert "Followupword" in call("read", "--thread", b.root["seq"])
    assert "Followupword" in call("search", "Followupword", "--channel", "work")
    assert "ana" in call("members")
    assert "Weekly checklist" in call("doc", "work")
    call("check", "separate", code=1)
    assert not b.replies()


def test_fresh_guest_without_listener_or_project_mapping(call, b, monkeypatch):
    (sharing.HOME / "mappings.json").unlink()
    monkeypatch.setattr(sharing, "watching", lambda: False)
    call("start", "--title", "Report", body="Starting.", code=1)
    assert not b.replies()
    receipt = call("start", "work", "--title", "Report", body="Starting.")
    (root,) = b.replies()
    assert not root.get("progress")
    assert f"{b.guest.base_url}/#msg/{root['id']}" in receipt
    assert "waiting for t3-share watch" in call("status")
    monkeypatch.setattr(sharing, "watching", lambda: True)
    assert "automatic replies on" in call("status")
    with sharing.locked() as state:
        state["routes"][THREAD]["origin"] = "https://other.example.org"
    call("update", body="Wrong board.", code=1)
    assert len(b.replies()) == 1
    call("stop")


def test_start_reuses_one_root_and_updates_are_guest_replies(call, b, tmp_path):
    title = "Build the evaluation report"
    for _ in range(2):
        call("start", "--title", title, body="Comparing two runs.")
    (root,) = b.replies()
    assert root["thread_id"] is None and title in root["body"]
    assert title in call("status")
    question = b.ask("What was tested?", parent=root)
    assert question["seq"] != question["id"]
    call("update", "--reply-to", question["seq"], body="Both runs finished.")
    report = tmp_path / "metric.csv"
    report.write_text("score\n3\n")
    call("result", "--file", report, body="Score attached.")
    call("handoff", body="Review the score.")
    _, update, result, handoff = b.replies()
    assert (
        update["reply_to"] == question["id"] and "Both runs finished." in update["body"]
    )
    assert "Score attached." in result["body"] and "metric.csv" in result["body"]
    assert result["attachments"] and "Review the score." in handoff["body"]
    assert all(r["thread_id"] == root["id"] for r in (update, result, handoff))
    assert all(r["sender"]["role"] == "guest" for r in b.replies())
    assert all(
        r["body"].endswith("\n\n" + footer()) and r["body"].count(footer()) == 1
        for r in b.replies()
    )
    assert "private-" not in json.dumps(b.replies()).replace(footer(), "")
    assert str(tmp_path) not in json.dumps(b.replies())
    recap = call("recap")
    assert "What was tested?" in recap and "Review the score." in recap
    assert "Shared update" not in recap


def test_reactions_and_updates_stay_in_the_active_root(call, b):
    call("start", "work", "--title", "Document changes", body="Drafting docs.")
    (root,) = b.replies()
    unrelated = b.ask("Another discussion")
    q = b.ask("Did this work?", parent=root)
    call("react", unrelated["seq"], "👍", code=1)
    call("update", "--reply-to", unrelated["seq"], body="Wrong root", code=1)
    call("react", q["seq"], "👍")
    assert not b.messages()[-2]["reactions"]
    reaction = b.messages()[-1]["reactions"][0]
    assert reaction["emoji"] == "👍" and reaction["by"][0]["id"] == b.me["id"]
    call("react", q["seq"], "👍", "--remove")
    assert not b.messages()[-1]["reactions"]
    assert len(b.replies()) == 1


def test_one_off_post_does_not_enroll_or_change_a_share(call, b, tmp_path):
    note = tmp_path / "note.md"
    note.write_text("An attachment")
    call("post", "work", "--file", note, body="Standalone note.")
    (note_post,) = b.replies()
    assert not note_post["thread_id"] and note_post["attachments"]
    assert "app.t3.codes" not in note_post["body"]
    call("update", body="Must require an active share.", code=1)
    call("start", "--title", "Current task", body="Starting.")
    root = b.replies()[-1]
    call("post", "--reply-to", note_post["seq"], body="One more detail.")
    call("update", body="Continuing.")
    _, _, detail, update = b.replies()
    assert detail["reply_to"] == note_post["id"]
    assert detail["body"] == "One more detail.\n\n" + footer()
    assert update["thread_id"] == root["id"]


def test_link_uses_live_title_without_markup_mentions_or_private_paths(
    call, b, monkeypatch
):
    meta = turns.preflight(THREAD, sharing.snapshot(THREAD)[0])
    monkeypatch.setattr(turns, "preflight", lambda tid, checkpoint: meta)
    meta["title"] = "Msgboard with T3: Setup Options"
    call("start", "--title", "Public task", body="Starting.")
    assert b.replies()[0]["body"].endswith(footer(name=meta["title"]))
    meta["title"] = "Revised [draft] *today* & @everyone"
    call("update", body="Second draft.")
    reply = b.replies()[-1]
    assert reply["body"].endswith(
        footer(name="Revised &#91;draft&#93; &#42;today&#42; &#38; &#64;everyone")
    )
    assert not reply.get("mentions")
    meta["title"] = "Report in /Users/test/private"
    call("result", body="Finished.")
    assert b.replies()[-1]["body"] == "**Result**\n\nFinished.\n\n" + footer(
        name="Public task"
    )


def test_wrong_thread_url_cannot_be_published(call, b, monkeypatch):
    meta = turns.preflight(THREAD, sharing.snapshot(THREAD)[0])
    monkeypatch.setattr(turns, "preflight", lambda tid, checkpoint: meta)
    url = meta["link"]
    meta["link"] = url + "-other"
    call("start", "--title", "Project", body="Do not send.", code=1)
    call("post", "work", "--reply-to", b.root["seq"], body="Do not send.", code=1)
    assert not b.replies()
    meta["link"] = url
    call("start", "--title", "Project", body="Corrected.")
    assert len(b.replies()) == 1


def test_retried_reply_keeps_original_link_after_rename(call, b, monkeypatch):
    meta = turns.preflight(THREAD, sharing.snapshot(THREAD)[0])
    monkeypatch.setattr(turns, "preflight", lambda tid, checkpoint: meta)
    call("start", "--title", "Project", body="Starting.")
    post = b.guest.post

    def lose_receipt(*args, **kwargs):
        post(*args, **kwargs)
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(b.guest, "post", lose_receipt)
        call("update", body="Testing.", code=1)
    meta["title"] = "Updated name"
    call("update", body="Testing.")
    call("result", body="Done.")
    _, first, second = b.replies()
    assert first["body"].endswith(footer())
    assert second["body"].endswith(footer(name="Updated name"))


def test_stop_restart_and_all_threads(call, b, monkeypatch):
    call("start", "--title", "First task", "--no-replies", body="Starting.")
    first = b.replies()[-1]
    call("listen", "on")
    call("listen", "off")
    call("stop")
    call("update", body="Stopped.", code=1)
    call("start", "--title", "First task", body="Starting.")
    second = b.replies()[-1]
    assert second["thread_id"] is None and second["id"] != first["id"]
    monkeypatch.setenv("T3CODE_THREAD_ID", "other")
    call("update", body="Wrong T3 thread.", code=1)
    call("start", "--title", "Second task", body="Starting elsewhere.")
    status = call("status", "--all")
    assert "First task" in status and "Second task" in status
    call("stop", "--all")
    call("update", body="Stopped.", code=1)
    monkeypatch.setenv("T3CODE_THREAD_ID", THREAD)
    call("update", body="Stopped.", code=1)


@pytest.mark.parametrize("account", ["owner", "bot"])
def test_no_fallback_to_person_or_other_agent(call, b, monkeypatch, account):
    monkeypatch.setattr(sharing, "client", lambda: nullcontext(getattr(b, account)))
    call("start", "--title", "Identity check", body="Do not send.", code=1)
    call("post", "work", body="Do not send.", code=1)
    assert not b.messages()


def test_no_publication_from_a_settled_thread(call, b, db):
    db[0].execute(
        "UPDATE orchestration_v2_projection_threads SET payload_json=? WHERE thread_id=?",
        (json.dumps({"settledAt": "yesterday"}), THREAD),
    )
    call("start", "--title", "Hidden thread", body="Do not send.", code=1)
    assert not b.messages()


def test_native_decision_waits_for_owner_and_deduplicates(call, b):
    args = ("ask", "--title", "Choose a format", "--option", "PDF", "--option", "HTML")
    call(*args, body="Which report format should we use?", code=1)
    call("start", "--title", "Report", body="Preparing the export.")
    for _ in range(2):
        assert "#tasks/" in call(*args, body="Which report format should we use?")
    (root,) = b.replies()
    (task,) = b.owner.tasks()["items"]
    assert task["anchor_id"] == root["id"]
    assert task["agent"]["id"] == b.me["id"] and task["answer"] is None
    assert [o["label"] for o in task["options"]] == ["PDF", "HTML"]
    assert len(b.messages()) == 1
