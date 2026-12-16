"""Real loopback discussion, local projection and CLI. Nothing leaves the fixture."""

import json
from types import SimpleNamespace
import pytest
from test_share_cli import footer
from test_share_observer import THREAD, plan, run
from t3_share import sharing, worker, turns

pytest_plugins = ["test_share_cli"]


@pytest.fixture(autouse=True)
def bridge(monkeypatch, b):
    stub = SimpleNamespace(answers={}, sent=[], fail=False)

    def send(tid, prompt):
        rid = f"request-{len(stub.sent)}"
        stub.sent.append((tid, prompt, rid))
        b.calls.append((tid, json.loads(prompt.splitlines()[-1])))
        if stub.fail:
            raise TimeoutError("CLI acknowledgement lost")
        return rid

    def find(tid, marker, path):
        return next(
            (
                rid
                for target, prompt, rid in stub.sent
                if tid == target and prompt.splitlines()[0] == marker
            ),
            None,
        )

    def result(tid, rid, path):
        assert (tid, rid) in [(target, run) for target, _, run in stub.sent]
        return stub.answers.get(rid, ("completed", "Verified chart."))

    monkeypatch.setattr(turns, "send", send)
    monkeypatch.setattr(turns, "find_run", find)
    monkeypatch.setattr(turns, "result", result)
    return stub


def test_progress_lifecycle_and_discussion_replies(call, b, db):
    call("start", "--title", "Chart exports", body="Checking the second chart.")
    (root,) = b.replies()
    assert root["progress"]["state"] == "running"
    plan(db, 2, 4)
    worker.cycle(wait=0)
    progress = b.replies()[0]["progress"]
    assert "2 of 4" in progress["label"]
    assert len(b.replies()) == 1
    run(db, "completed")
    worker.cycle(wait=0)
    completed = b.replies()[0]["progress"]
    assert completed["state"] == "done"
    assert "private" not in json.dumps(completed)
    run(db, "running", ordinal=2, rid="next")
    call("recap")
    worker.cycle(wait=0)
    assert b.replies()[0]["progress"] == completed
    run(db, "completed", ordinal=2, rid="next")
    question = b.ask("How far along?", parent=root)
    worker.cycle(wait=0)
    assert b.replies()[0]["progress"] == completed
    worker.cycle(wait=0)
    assert b.replies()[-1]["reply_to"] == question["id"]
    assert b.calls == [(THREAD, question["body"])]
    worker.cycle(wait=0)
    assert len(b.replies()) == 2


def test_idle_worker_no_client_and_stop_during_inference(call, b, monkeypatch):
    def refused():
        pytest.fail("No client allowed when stopped.")

    with monkeypatch.context() as m:
        m.setattr(sharing, "client", refused)
        worker.cycle(wait=0)
    call("start", "--title", "Report", body="Pending tests.")
    (root,) = b.replies()
    b.ask("Results?", parent=root)

    worker.cycle(wait=0)
    assert b.calls and b.messages()[-1]["reactions"]
    call("stop")
    worker.cycle(wait=0)
    assert len(b.replies()) == 1 and not b.messages()[-1]["reactions"]
    monkeypatch.setattr(sharing, "client", refused)
    worker.cycle(wait=0)
    call("stop")


def test_muted_period_is_not_replayed(call, b):
    call("start", "--no-replies", "--title", "Draft", body="Draft available.")
    (root,) = b.replies()
    b.ask("Earlier request", parent=root)
    call("listen", "on")
    q = b.ask("New request", parent=root)
    worker.cycle(wait=0)
    assert b.calls == [(THREAD, q["body"])]
    call("listen", "off")
    b.ask("Muted request", parent=root)
    call("listen", "on")
    worker.cycle(wait=0)
    assert len(b.calls) == 1


def test_deactivate_hidden_thread_before_taking_work(call, b, db):
    call("start", "--title", "Report", body="Pending tests.")
    (root,) = b.replies()
    b.ask("What happened?", parent=root)
    db[0].execute(
        "UPDATE orchestration_v2_projection_threads SET archived_at = 42 WHERE thread_id=?",
        (THREAD,),
    )
    worker.cycle(wait=0)
    assert not b.calls
    with sharing.locked() as state:
        assert not state["routes"]


def test_lost_receipt_retry_reuses_root_and_keeps_missed_reply(call, b, monkeypatch):
    original = b.guest.post

    def flaky(*args, **kwargs):
        original(*args, **kwargs)
        raise TimeoutError("test-only")

    with monkeypatch.context() as m:
        m.setattr(b.guest, "post", flaky)
        call("start", "--title", "Report", body="Pending tests.", code=1)
    (root,) = b.replies()
    q = b.ask("Did this work?", parent=root)
    call("start", "--title", "Report", body="Changed text.", code=1)
    call("start", "--title", "Report", body="Pending tests.")
    assert len(b.replies()) == 1
    worker.cycle(wait=0)
    worker.cycle(wait=0)
    assert b.replies()[-1]["reply_to"] == q["id"]


def test_before_and_secret_rejection(call, b):
    b.ask("Recent message")
    assert "Recent message" not in call("read", "--before", b.messages()[-1]["seq"])
    for text in (
        "@everyone start work",
        "Visit /Users/test/story",
        "hf_" + "Z" * 24,
        "token=abc",
        "https://foo/?access_token=secret",
    ):
        call("post", body=text, code=1)
    assert not b.replies()


def test_progress_failure_preserves_pending_checkpoint(call, b, db, monkeypatch):
    call("start", "--title", "Tests", body="Running checks.")
    plan(db, 1, 3)

    def fail(*a, **kw):
        raise TimeoutError("redacted")

    with monkeypatch.context() as m:
        m.setattr(b.guest, "set_progress", fail)
        worker.cycle(wait=0)
        assert "TimeoutError" in call("status")
    worker.cycle(wait=0)
    assert "1 of 3" in b.replies()[0]["progress"]["label"]
    assert "TimeoutError" not in call("status")


def test_two_shares_same_guest_exact_delivery_out_of_order(
    call, b, monkeypatch, bridge
):
    call("start", "--title", "First", body="First discussion.")
    (first,) = b.replies()
    monkeypatch.setenv("T3CODE_THREAD_ID", "other")
    call("start", "--title", "Second", body="Second discussion.")
    second = b.replies()[-1]
    b.ask("Ignore me", parent=first, who=b.ana)
    b.ask("@t3 ignore me", parent=second, who=b.bot)
    b.owner.post(b.cid, "@t3 which discussion?")
    q1 = b.ask("Explain the first", parent=first)
    q2 = b.ask("Other question", parent=second)
    worker.cycle(wait=0)
    assert b.calls == [(THREAD, q1["body"]), ("other", q2["body"])]
    bridge.answers["request-0"] = ("pending", None)
    bridge.answers["request-1"] = ("completed", "Second answer.")
    worker.cycle(wait=0)
    assert [(r["thread_id"], r["reply_to"], r["body"]) for r in b.replies()[2:]] == [
        (second["id"], q2["id"], "Second answer.\n\n" + footer("other", "Other chart"))
    ]
    bridge.answers["request-0"] = ("completed", "First answer.")
    worker.cycle(wait=0)
    assert (
        b.replies()[-1]["thread_id"] == first["id"]
        and b.replies()[-1]["reply_to"] == q1["id"]
    )
    assert b.replies()[-1]["body"] == "First answer.\n\n" + footer()
    nested = b.ask("How?", parent=b.replies()[-1])
    worker.cycle(wait=0)
    worker.cycle(wait=0)
    assert (
        b.calls[-1] == (THREAD, "How?") and b.replies()[-1]["reply_to"] == nested["id"]
    )


def test_recover_lost_submission_no_repeat_on_restart(call, b, bridge):
    call("start", "--title", "Task", body="Focus.")
    (root,) = b.replies()
    q = b.ask("What happened exactly?", parent=root)
    bridge.fail = True
    worker.cycle(wait=0)
    assert len(bridge.sent) == 1
    assert q["body"] not in (sharing.HOME / "state.json").read_text()
    worker.cycle(wait=0)
    worker.cycle(wait=0)
    assert len(bridge.sent) == 1 and len(b.replies()) == 2
    assert b.replies()[-1]["reply_to"] == q["id"]
    assert not any(row["reactions"] for row in b.messages())


def test_retry_guest_post_no_extra_t3_turn(call, b, bridge, monkeypatch):
    call("start", "--title", "Task", body="Focus.")
    (root,) = b.replies()
    b.ask("What happened?", parent=root)
    worker.cycle(wait=0)
    post = b.guest.post

    def lost(*a, **kw):
        post(*a, **kw)
        raise TimeoutError

    with monkeypatch.context() as m:
        m.setattr(b.guest, "post", lost)
        worker.cycle(wait=0)
    worker.cycle(wait=0)
    assert len(b.replies()) == 2 and len(bridge.sent) == 1
    assert not any(row["reactions"] for row in b.messages())


def test_one_turn_at_a_time_per_root(call, b, bridge):
    call("start", "--title", "Task", body="Focus.")
    (root,) = b.replies()
    first = b.ask("First.", parent=root)
    second = b.ask("Second.", parent=root)
    worker.cycle(wait=0)
    bridge.answers["request-0"] = ("pending", None)
    worker.cycle(wait=0)
    assert b.calls == [(THREAD, "First.")]
    bridge.answers["request-0"] = ("completed", "Finished.")
    for i in range(3):
        worker.cycle(wait=0)
    assert b.calls == [(THREAD, "First."), (THREAD, "Second.")]
    assert [r["reply_to"] for r in b.replies()[1:]] == [first["id"], second["id"]]


def test_edited_owner_message_invalidates_response(call, b):
    call("start", "--title", "Task", body="Focus.")
    (root,) = b.replies()
    q = b.ask("Question", parent=root)
    worker.cycle(wait=0)
    b.owner.edit(b.cid, q["id"], "Changed question")
    worker.cycle(wait=0)
    assert len(b.replies()) == 1 and not b.messages()[-1]["reactions"]


def test_no_manual_publication_in_routed_turn(call, b, db, bridge):
    call("start", "--title", "Task", body="Focus.")
    (root,) = b.replies()
    b.ask("Question", parent=root)
    worker.cycle(wait=0)
    run(db, "completed")
    run(db, "running", ordinal=2, rid="request-0")
    call("result", body="Duplicate.", code=1)
    call("post", body="Duplicate.", code=1)
    run(db, "completed", ordinal=2, rid="request-0")
    bridge.answers["request-0"] = ("completed", "Done.")
    worker.cycle(wait=0)
    assert [r["body"] for r in b.replies()[1:]] == ["Done.\n\n" + footer()]


@pytest.mark.parametrize(
    "reply",
    [
        "token=private",
        "file:///Users/private/item",
        "[T3 msgboard reply private]",
        "private" * 2000,
    ],
)
def test_private_content_is_not_forwarded(reply):
    assert "private" not in worker._public_answer("completed", reply)
    assert "private data" not in worker._public_answer("manual", "private data")
