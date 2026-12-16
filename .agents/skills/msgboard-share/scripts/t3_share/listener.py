"""Route owner replies from guest-started msgboard discussions to their original T3 threads."""

import re

from msgboard.client import BoardError

EYES = "👀"
_IDENTITY = ("id", "external_id", "role", "identity_type")
_GROUP = re.compile(
    r"(?<![\w@/])@(?:all|agents|myagents|humans|people|everyone|here)(?![\w-])", re.I
)


def _verify(board, me):
    current = board.me()
    owner = current.get("owner") or {}
    if (
        current.get("identity_type") != "agent"
        or current.get("role") != "guest"
        or owner.get("identity_type") != "user"
        or owner["id"] != (me.get("owner") or {}).get("id")
        or not current["permissions"]["post"]
        or any(current[k] != me.get(k) for k in _IDENTITY)
    ):
        raise ValueError("The listener needs the configured guest agent and owner.")


def _can_post(board, route):
    if route.get("origin", board.base_url) != board.base_url:
        return False
    return any(
        c["id"] == route["cid"]
        and c["name"] == route["channel"]
        and c["kind"] in {"public", "private"}
        and c["member"]
        and not c["archived"]
        and c.get("posting_mode", "normal") == "normal"
        for c in board.list_channels()
    )


def _message(board, mid):
    try:
        return board._request("GET", f"/messages/{mid}").json()
    except BoardError as exc:
        if exc.status in (403, 404):
            return None
        raise


def _guest_root(board, me, route):
    root = _message(board, route["root"])
    return (
        root
        and root["id"] == route["root"]
        and root["channel_id"] == route["cid"]
        and not root["thread_id"]
        and not root["reply_to"]
        and not root["history"]
        and all(root["sender"][key] == me[key] for key in _IDENTITY)
    )


def _owner_reply(m, me, route):
    return (
        m["channel_id"] == route["cid"]
        and m["thread_id"] == route["root"]
        and m["reply_to"] is not None
        and m["sender"]["identity_type"] == "user"
        and m["sender"]["id"] == me["owner"]["id"]
    )


def _addressed(m, me, route):
    channel = m["channel"]
    if (
        not _owner_reply(m, me, route)
        or channel["kind"] not in {"public", "private"}
        or channel["id"] != route["cid"]
        or channel["name"] != route["channel"]
        or m["id"] <= route.get("after", 0)
        or m.get("edited_at") is not None
        or m["history"]
        or any(m["sender"].get(k) for k in ("disabled", "suspended", "imported"))
        or not m["body"].strip()
        or _GROUP.search(m["body"])
    ):
        return False
    # A previous agent can change suggested_responder. The owner selected the
    # discussion explicitly, so plain replies follow its root even when nested.
    if not m["mentions"]:
        return m["reason"] == "reply" and not m["body"].lstrip().startswith("@")
    return (
        m["reason"] == "mention"
        and m.get("suggested_responder") is True
        and all(e["id"] == me["id"] and e.get("as") for e in m["mentions"])
    )


def _lead(m):
    return next(
        (
            actor["id"]
            for reaction in m["reactions"]
            if reaction["emoji"] == EYES
            for actor in reaction["by"]
            if actor["identity_type"] == "agent"
        ),
        None,
    )


def _available(board, me, route, m, claimed):
    """Check edits, first eyes and existing replies, including those past the first page."""
    after = m["seq"] - 1
    while True:
        page = board._request(
            "GET",
            f"/channels/{route['cid']}/messages",
            params={"thread": route["root"], "after": after, "limit": 100},
        ).json()
        rows = page["messages"]
        if not rows:
            return False
        if after == m["seq"] - 1:
            current = rows[0]
            if (
                current["id"] != m["id"]
                or not _owner_reply(current, me, route)
                or current.get("edited_at") is not None
                or current["body"] != m["body"]
                or _lead(current) not in ((me["id"],) if claimed else (None, me["id"]))
            ):
                return False
        if any(
            r["reply_to"] == m["id"] and r["sender"]["identity_type"] == "agent"
            for r in rows
        ):
            return False
        if not page["has_more"]:
            return True
        if page["next_cursor"] <= after:
            return False
        after = page["next_cursor"]


def inspect_reply(board, me, route, mid, *, claimed=False):
    """Return the current owner message only while this route is still eligible."""
    _verify(board, me)
    if route.get("listen", True) is not True or not _can_post(board, route):
        return None
    latest = board.activity_page(after=mid - 1, limit=1)["messages"]
    if not latest or latest[0]["id"] != mid or not _addressed(latest[0], me, route):
        return None
    m = latest[0]
    if _guest_root(board, me, route) and _available(board, me, route, m, claimed):
        return m
    return None


def claim(board, me, route, mid):
    """Acquire first eyes. Retrying an existing claim by this guest is harmless."""
    if not inspect_reply(board, me, route, mid):
        return False
    row = board.react(route["cid"], mid, EYES)
    if (
        row["id"] == mid
        and _owner_reply(row, me, route)
        and row["edited_at"] is None
        and _lead(row) == me["id"]
    ):
        return True
    release(board, me, route, mid)
    return False


def release(board, me, route, mid):
    """Clear our eyes even if the share was stopped or the owner edited the question."""
    _verify(board, me)
    if not _can_post(board, route):
        return
    row = _message(board, mid)
    if (
        row
        and row["id"] == mid
        and _owner_reply(row, me, route)
        and any(r["emoji"] == EYES and r["me"] for r in row["reactions"])
    ):
        board.unreact(route["cid"], mid, EYES)


def deliver(board, me, route, mid, body):
    """Publish a checked T3 answer once, under the exact question, as the guest."""
    if (
        not body
        or not body.strip()
        or not inspect_reply(board, me, route, mid, claimed=True)
    ):
        return False
    cid = route["cid"]
    key = f"t3-share-{me['id']}-{cid}-{mid}"
    sent = board.post(
        cid, body.strip().replace("@", "＠"), reply_to=mid, request_id=key
    )
    if (
        sent["reply_to"] != mid
        or sent["thread_id"] != route["root"]
        or sent["channel_id"] != cid
        or sent["request_id"] != key
        or any(sent["sender"][k] != me[k] for k in _IDENTITY)
    ):
        raise ValueError("Could not verify the guest reply.")
    return True


def run_page(board, me, routes, cursor, *, wait=0, enqueue=None):
    """Enqueue eligible owner replies only. A missing cursor starts at the present."""
    _verify(board, me)
    if cursor is None:
        return board.activity_page(limit=1)["next_cursor"]
    page = board.activity_page(after=cursor, wait=wait)
    active = {}
    for route in routes:
        if route.get("listen", True) is True:
            key = route["cid"], route["root"]
            if key in active:
                raise ValueError("Ambiguous shared discussion.")
            active[key] = route
    if enqueue is not None:
        for m in page["messages"]:
            route = active.get((m["channel_id"], m["thread_id"]))
            if route and m["id"] > cursor and _addressed(m, me, route):
                if (
                    _can_post(board, route)
                    and _guest_root(board, me, route)
                    and _available(board, me, route, m, False)
                ):
                    enqueue(route, m)
    return page["next_cursor"]
