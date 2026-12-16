"""Loopback tests with the pinned msgboard server and real invitation, trust and thread rules."""

import io
from contextlib import ExitStack, redirect_stdout

import pytest
from msgboard import cli
from msgboard.client import Client
from msgboard.local import ThreadedServer

from t3_share.listener import claim, deliver, inspect_reply, release, run_page


class Discussion:
    def __init__(self, stack, server, operator):
        def join(inviter, kind, name, **options):
            invite = inviter.create_invite(kind, **options)
            return stack.enter_context(Client.join(server.url, invite["code"], name))

        self.owner = join(operator, "human", "owner", role="admin")
        self.cid = self.owner.create_channel("work", private=True)["id"]
        self.guest = join(self.owner, "agent", "t3", channels=[self.cid], role="guest")
        self.bot = join(
            self.owner, "agent", "otherbot", channels=[self.cid], role="guest"
        )
        self.ana = join(self.owner, "human", "ana", channels=[self.cid])
        self.me = self.guest.me()
        self.root = self.guest.post(self.cid, "Shared update")
        self.route = dict(
            cid=self.cid,
            channel="work",
            root=self.root["id"],
            title="Hidden local title",
        )
        self.cursor = run_page(self.guest, self.me, [self.route], None)
        self.calls = []

    def ask(self, body, who=None, parent=None):
        return (who or self.owner).post(
            self.cid, body, reply_to=(parent or self.root)["id"]
        )

    def messages(self):
        return self.owner.read(self.cid, after=self.root["seq"])["messages"]

    def replies(self):
        return [r for r in self.messages() if r["sender"]["id"] == self.me["id"]]

    def answer(self, context, question):
        self.calls.append((context, question))
        return "See @otherbot"

    def run(self, **kw):
        kw.setdefault("enqueue", lambda route, m: self.calls.append((route, m)))
        return run_page(self.guest, self.me, [self.route], self.cursor, **kw)


@pytest.fixture
def b(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    with ExitStack() as stack:
        with redirect_stdout(io.StringIO()):
            assert cli.main(["init", "--data-dir", str(tmp_path)]) == 0
        server = stack.enter_context(ThreadedServer(tmp_path))
        operator = stack.enter_context(
            Client(server.url, (tmp_path / "operator.token").read_text().strip())
        )
        yield Discussion(stack, server, operator)


def test_plain_owner_question_and_verified_guest_answer(b):
    q = b.ask("What happened?")
    assert b.run() >= q["id"]
    ((route, message),) = b.calls
    assert route == b.route and message["id"] == q["id"]
    assert message["body"] == q["body"] and message["seq"] == q["seq"]
    assert inspect_reply(b.guest, b.me, route, q["id"]) == message
    assert not deliver(b.guest, b.me, route, q["id"], "Unclaimed")
    assert claim(b.guest, b.me, route, q["id"])
    assert inspect_reply(b.guest, b.me, route, q["id"], claimed=True)
    assert not deliver(b.guest, b.me, route, q["id"], " ")
    assert deliver(b.guest, b.me, route, q["id"], "See @otherbot")
    release(b.guest, b.me, route, q["id"])
    (answer,) = b.replies()
    assert answer["body"] == "See ＠otherbot" and not answer["mentions"]
    assert (
        answer["sender"]["identity_type"] == "agent"
        and answer["sender"]["role"] == "guest"
    )
    assert answer["thread_id"] == b.root["id"] and answer["reply_to"] == q["id"]
    assert answer["request_id"] == f"t3-share-{b.me['id']}-{b.cid}-{q['id']}"
    assert not b.messages()[0]["reactions"]
    b.run()
    assert len(b.calls) == 1


def test_nested_replies_match_original_discussion_across_multiple_threads(b):
    other = b.guest.post(b.cid, "Second project")
    other_route = dict(b.route, title="Other", root=other["id"])
    teammate = b.ask("Following up", who=b.ana)
    first = b.ask("Can you expand on this?", parent=teammate)
    previous = b.ask("Update", who=b.guest, parent=other)
    second = b.ask("@t3 please explain", parent=previous)
    b.ask("Different agent", who=b.bot)
    third = b.ask("Next step?")
    run_page(
        b.guest,
        b.me,
        [b.route, other_route],
        b.cursor,
        enqueue=lambda r, m: b.calls.append((r, m["id"])),
    )
    assert b.calls == [
        (b.route, first["id"]),
        (other_route, second["id"]),
        (b.route, third["id"]),
    ]
    assert not claim(b.guest, b.me, b.route, second["id"])
    assert claim(b.guest, b.me, other_route, second["id"])
    assert not deliver(b.guest, b.me, b.route, second["id"], "wrong destination")
    assert deliver(b.guest, b.me, other_route, second["id"], "here")
    assert b.replies()[-1]["thread_id"] == other["id"]


def test_initialization_and_route_opt_out(b):
    q = b.ask("@t3 question")
    assert (
        run_page(b.guest, b.me, [b.route], None, enqueue=lambda *args: pytest.fail())
        >= q["id"]
    )
    assert b.run(enqueue=None) >= q["id"]
    b.route["listen"] = False
    b.run()
    assert not claim(b.guest, b.me, b.route, q["id"])
    b.route.update(listen=True, after=q["id"])
    b.run()
    b.route.update(after=0, channel="another")
    b.run()
    assert not b.calls and not b.replies()


def test_only_owner_and_single_target_in_enrolled_conversation(b):
    b.owner.post(b.cid, "@t3 top level")
    for who in [b.ana, b.bot, b.guest]:
        b.ask("@t3 do something", who=who)
        b.ask("Plain question", who=who)
    for text in [
        "@otherbot answer this",
        "@agents anyone?",
        "@missing unknown mention",
        "@t3 @otherbot status?",
        "@t3 @all anyone?",
        "@myagents status",
        "@t3 @ana hi",
    ]:
        b.ask(text)
    other = b.guest.post(b.cid, "Another discussion")
    b.ask("A different discussion", parent=other)
    dm = b.owner.open_dm(b.me["id"])
    b.owner.post(dm["id"], "@t3 direct message")
    before = b.replies()
    b.run()
    assert not b.calls
    q = b.ask("@t3 directly addressing you")
    b.run()
    assert [m["id"] for _, m in b.calls] == [q["id"]]
    assert b.replies() == before


def test_guest_root_must_be_original_and_unambiguous(b):
    root = b.owner.post(b.cid, "I am not the guest")
    b.ask("@t3 elsewhere", parent=root)
    route = dict(b.route, root=root["id"])
    run_page(b.guest, b.me, [route], b.cursor, enqueue=lambda *a: pytest.fail())
    with pytest.raises(ValueError, match="Ambiguous"):
        run_page(
            b.guest,
            b.me,
            [b.route, dict(b.route, tid="second")],
            b.cursor,
            enqueue=lambda *a: pytest.fail(),
        )


def test_no_wakeups_for_non_owner_even_when_a_mention_is_trusted(b):
    b.owner.set_ping_trust(mode="trusted")
    b.ask("@t3 what about it?", who=b.ana)
    b.ask("Plain follow-up", who=b.bot)
    q = b.ask("Please reply here")
    b.run()
    assert [m["id"] for _, m in b.calls] == [q["id"]]


def test_first_agent_eyes_or_an_existing_answer_wins(b):
    q = b.ask("@t3 status?")
    b.bot.react(b.cid, q["id"], "👀")
    busy = b.ask("@t3 status now?")
    b.ask("Already answered", who=b.bot, parent=busy)
    b.run()
    assert not b.calls and not b.replies()
    assert not claim(b.guest, b.me, b.route, q["id"])
    b.bot.unreact(b.cid, q["id"], "👀")
    assert claim(b.guest, b.me, b.route, q["id"])
    b.ask("Late answer", who=b.bot, parent=q)
    assert not deliver(b.guest, b.me, b.route, q["id"], "Should stay silent")
    release(b.guest, b.me, b.route, q["id"])
    assert not b.replies() and not b.messages()[0]["reactions"]


@pytest.mark.parametrize("change", ["disabled", "edit", "unclaimed", "membership"])
def test_recheck_before_delivery(b, change, monkeypatch):
    q = b.ask("Original question")
    assert claim(b.guest, b.me, b.route, q["id"])
    if change == "disabled":
        b.route["listen"] = False
    elif change == "edit":
        b.owner.edit(b.cid, q["id"], "Changed question")
    elif change == "membership":
        monkeypatch.setattr(b.guest, "list_channels", lambda: [])
    else:
        b.guest.unreact(b.cid, q["id"], "👀")
    assert not inspect_reply(b.guest, b.me, b.route, q["id"], claimed=True)
    assert not deliver(b.guest, b.me, b.route, q["id"], "No")
    if change != "membership":
        release(b.guest, b.me, b.route, q["id"])
        assert not b.messages()[0]["reactions"]
    assert not b.replies()


def test_edit_before_activity_and_deleted_question(b):
    q = b.ask("Original question")
    b.owner.edit(b.cid, q["id"], "New question")
    b.run()
    assert not b.calls and not claim(b.guest, b.me, b.route, q["id"])
    b.owner.delete_message(b.cid, q["id"])
    assert not inspect_reply(b.guest, b.me, b.route, q["id"])
    release(b.guest, b.me, b.route, q["id"])


def test_fail_closed_on_human_or_different_owner(b):
    b.ask("Should never answer")
    with pytest.raises(ValueError, match="guest agent"):
        run_page(b.owner, b.owner.me(), [b.route], b.cursor)
    b.me["owner"] = b.ana.me()
    with pytest.raises(ValueError, match="guest agent"):
        b.run()
    assert not b.calls and not b.replies()


def test_recovery_after_restart_and_lost_receipt(b, monkeypatch):
    q = b.ask("Can you share a short answer?")
    assert claim(b.guest, b.me, b.route, q["id"])
    assert claim(b.guest, b.me, b.route, q["id"])
    assert b.messages()[0]["reactions"][0]["count"] == 1
    original = b.guest.post

    def lost(*a, **kw):
        original(*a, **kw)
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(b.guest, "post", lost)
        with pytest.raises(TimeoutError):
            deliver(b.guest, b.me, b.route, q["id"], "Only once")
    assert not deliver(b.guest, b.me, b.route, q["id"], "Duplicate")
    release(b.guest, b.me, b.route, q["id"])
    release(b.guest, b.me, b.route, q["id"])
    assert len(b.replies()) == 1 and not b.messages()[0]["reactions"]


def test_two_agents_claim_simultaneously(b, monkeypatch):
    q = b.ask("Status?")
    original = b.guest.react

    def race(cid, mid, emoji):
        b.bot.react(cid, mid, emoji)
        return original(cid, mid, emoji)

    monkeypatch.setattr(b.guest, "react", race)
    assert not claim(b.guest, b.me, b.route, q["id"])
    assert not b.replies() and not b.calls
    assert b.messages()[0]["reactions"][0]["count"] == 1
    assert b.messages()[0]["reactions"][0]["by"][0]["id"] == b.bot.me()["id"]


def test_enqueue_exception_prevents_a_cursor_advance(b):
    q = b.ask("Retry later")

    def fail(*args):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        b.run(enqueue=fail)
    b.run()
    assert [m["id"] for _, m in b.calls] == [q["id"]]


def test_answer_check_follows_pagination_in_the_bound_thread(b, monkeypatch):
    q = b.ask("Did this work?")
    b.ask("Me too", who=b.ana)
    b.ask("Answered", who=b.bot, parent=q)
    original = b.guest._request

    def paged(method, path, **options):
        if path == f"/channels/{b.cid}/messages" and method == "GET":
            options["params"]["limit"] = 1
        return original(method, path, **options)

    monkeypatch.setattr(b.guest, "_request", paged)
    b.run()
    assert not b.calls
    assert not claim(b.guest, b.me, b.route, q["id"])


def test_refuse_unverified_receipt(b, monkeypatch):
    q = b.ask("Did this work?")
    assert claim(b.guest, b.me, b.route, q["id"])
    post = b.guest.post

    def altered(*a, **kw):
        sent = post(*a, **kw)
        sent["sender"] = b.owner.me()
        return sent

    monkeypatch.setattr(b.guest, "post", altered)
    with pytest.raises(ValueError, match="verify"):
        deliver(b.guest, b.me, b.route, q["id"], "Sent safely")
    assert len(b.replies()) == 1
    assert not deliver(b.guest, b.me, b.route, q["id"], "Do not retry")
