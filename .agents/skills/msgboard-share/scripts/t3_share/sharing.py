"""Local guest, privacy boundary, durable subscriptions and board operations."""

import fcntl
import json
import os
import re
import secrets
import sqlite3
import stat
import tempfile
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote, urlsplit
from uuid import UUID

import httpx
from markdown_it import MarkdownIt
from msgboard.client import Client

from . import artifacts, observer, turns

HOME = Path.home() / ".config/t3-msgboard/share"
DB = Path.home() / ".t3/userdata/statev2.sqlite"
PRIVATE = re.compile(
    r"(?i)(?:\b(?:file:|t3(?:code|-thread)?:(?=\S)|localhost\b|127\.0\.0\.1\b)|/(?:Users|home|private|var/folders|tmp)/|"
    r"\b[a-z]{2,12}_[a-f0-9]{16}\.[A-Za-z0-9_-]{32,}|https?://[^/\s]+:[^/\s]+@|"
    r"@(?:all|here|agents|humans|people|everyone|myagents)\b|"
    r"(?:^|\s)~/|[?&](?:access_token|signature|x-amz-signature|x-goog-signature|key|token)=)"
)


class Problem(ValueError):
    """Fixed local diagnostic. Never pass through API responses, payloads or credentials."""


def digest(*parts):
    return sha256(
        json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def safe_text(text):
    if (
        not text.strip()
        or len(text.encode()) > 12000
        or PRIVATE.search(text)
        or artifacts._SECRET.search(text.encode())
        or any(ord(c) < 32 and c not in "\n\t" for c in text)
    ):
        raise Problem(
            "Use a short team-safe message. Remove credentials, private paths and group mentions."
        )
    return text.strip()


def directory():
    HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = HOME.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise Problem("Sharing configuration must be a private directory.")


def board_origin(url):
    """Only an explicit HTTPS origin may receive the guest token."""
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?/?", url):
        raise Problem("Use the board's HTTPS origin without a path, query or invite.")
    parts = urlsplit(url)
    if not parts.hostname or parts.port == 0:
        raise Problem("Invalid board address.")
    return url.removesuffix("/")


def guest():
    directory()
    try:
        fd = os.open(HOME / "guest.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        raise Problem(
            "No guest configured. Run t3-share configure --help in your own terminal."
        ) from None
    with os.fdopen(fd) as f:
        info = os.fstat(f.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise Problem("Guest credentials must be private.")
        data = json.load(f)
    data["origin"] = board_origin(data["origin"])
    if not data["token"] or not data["handle"]:
        raise Problem("The configured guest is unavailable.")
    return data


def client():
    g = guest()
    return connect(g["origin"], g["token"])


def connect(origin, token):
    return Client(
        board_origin(origin),
        token,
        timeout=12,
        max_retries=2,
        transport=httpx.HTTPTransport(trust_env=False),
    )


def identity(board):
    me = board.me()
    owner = me.get("owner") or {}
    if (
        me.get("role") != "guest"
        or me.get("identity_type") != "agent"
        or not me.get("id")
        or not me.get("external_id")
        or owner.get("identity_type") != "user"
        or not owner.get("id")
        or not me.get("permissions", {}).get("post")
    ):
        raise Problem("Use a guest agent with a human owner and permission to post.")
    return me


def memberships(board):
    return {
        c["name"]: c["id"]
        for c in board.list_channels()
        if c["kind"] in ("private", "public")
        and c["member"]
        and not c["archived"]
        and c.get("posting_mode", "normal") == "normal"
        and re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", c["name"])
    }


def verify(board, route=None):
    g = guest()
    if route and route.get("origin", board.base_url) != board.base_url:
        raise Problem("The discussion belongs to a different board.")
    me = identity(board)
    if (
        me["id"] != g["agent"]
        or me["external_id"] != g["handle"]
        or me["owner"]["id"] != g["owner"]
    ):
        raise Problem("The guest or its owner has changed.")
    channels = {
        name: cid
        for name, cid in memberships(board).items()
        if g["channels"].get(name, cid) == cid
    }
    if route and channels.get(route["channel"]) != route["cid"]:
        raise Problem("The guest no longer has the original channel.")
    return me, channels


def atomic(path, content):
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


@contextmanager
def lock(name, nonblocking=False):
    directory()
    with os.fdopen(
        os.open(HOME / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+"
    ) as f:
        fcntl.flock(f, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield


def watching():
    """A lock held by the worker distinguishes an active listener from a saved route."""
    try:
        with lock("watch.lock", nonblocking=True):
            return False
    except BlockingIOError:
        return True


def save(state):
    atomic(HOME / "state.json", json.dumps(state, sort_keys=True))


@contextmanager
def locked():
    with lock("state.lock"):
        path = HOME / "state.json"
        state = (
            json.loads(path.read_text())
            if path.exists()
            else {"routes": {}, "cursor": None}
        )
        before = json.dumps(state, sort_keys=True)
        yield state
        if before != json.dumps(state, sort_keys=True):
            save(state)


def thread_id():
    tid = os.environ.get("T3CODE_THREAD_ID")
    if not tid:
        raise Problem("Run this command inside the relevant T3 thread.")
    return tid


def snapshot(tid, route=None):
    previous = route["checkpoint"] if route else None
    return observer.observe(tid, previous, db_path=DB)


def require_local_turn(state, tid):
    """Prevent an inbound turn from publishing both a manual post and an automatic answer."""
    for job in state.get("jobs", {}).values():
        if job["tid"] != tid or job["stage"] not in {"sending", "running"}:
            continue
        dispatched = job.get("rid")
        with closing(
            sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
        ) as db:
            active = db.execute(
                "SELECT 1 FROM orchestration_v2_projection_runs "
                "WHERE thread_id=? AND run_id=? AND status IN ('starting','running','waiting','preparing')",
                (tid, dispatched),
            ).fetchone()
        if not dispatched or active:
            raise Problem(
                "This reply will be delivered automatically. Return only the team-safe answer."
            )


def default_channel(snapshot):
    path = HOME / "mappings.json"
    return (
        json.loads(path.read_text()).get(snapshot["project"]) if path.exists() else None
    )


def target(channels, name, checkpoint=None, route=None):
    if name:
        name = name.removeprefix("#")
    elif route:
        name = route["channel"]
    elif checkpoint:
        name = default_channel(checkpoint)
    if not name:
        raise Problem("No channel is mapped. Choose one from t3-share channels.")
    if name not in channels:
        raise Problem(
            "This guest has no verified access to that channel. Check t3-share channels."
        )
    return {"channel": name, "cid": channels[name]}


def thread_footer(tid, checkpoint, fallback=""):
    """Bind the title and public-facing URL to the same verified desktop thread."""
    thread = turns.preflight(tid, checkpoint)
    environment = UUID(DB.with_name("environment-id").read_text().strip())
    url = f"https://app.t3.codes/threads/{environment}/{quote(tid, safe='')}"
    if thread.get("link") != url:
        raise Problem("T3 did not return a verified link for the originating thread.")
    # Entities keep markup literal and prevent a title from tagging anyone.
    for candidate in (thread.get("title"), fallback, "T3 thread"):
        if not isinstance(candidate, str):
            continue
        title = " ".join(candidate.split())
        if len(title) > 512 or re.search(
            r"(?i)://|[\u202a-\u202e\u2066-\u2069]", title
        ):
            continue
        try:
            safe_text(title.replace("@", "＠"))
        except Problem:
            continue
        label = "".join(f"&#{ord(c)};" if c in "\\[]<>`*_~$@&|" else c for c in title)
        return f"[{label}]({url})"


def with_footer(body, footer):
    if not footer or body == footer:
        return body
    body = body.removesuffix("\n\n" + footer)
    if "```" in body or "~~~" in body:
        # A truncated code sample must not turn the link into literal code.
        last = MarkdownIt().parse(f"{body}\n\n{footer}")[-1]
        if last.type == "fence":
            body += "\n" + last.markup
    return f"{body}\n\n{footer}"


def by_seq(board, dest, seq):
    if seq is None or seq < 1:
        raise Problem("Use a positive channel post number.")
    rows = board.read(dest["cid"], after=seq - 1, limit=1)["messages"]
    if not rows or rows[0]["channel_id"] != dest["cid"] or rows[0]["seq"] != seq:
        raise Problem("Post number unavailable in this channel.")
    row = rows[0]
    if "root" in dest and (row["thread_id"] or row["id"]) != dest["root"]:
        raise Problem("This post belongs to a different conversation.")
    return row


def discussion(board, dest, root=None, limit=30, before=None):
    params = {"limit": limit, "before": before if before is not None else 2**53 - 1}
    if root is not None:
        params["thread"] = root
    page = board._request(
        "GET", f"/channels/{dest['cid']}/messages", params=params
    ).json()
    rows = [
        r
        for r in page["messages"]
        if r["channel_id"] == dest["cid"]
        and (root is None or (r["thread_id"] or r["id"]) == root)
    ]
    return rows, page.get("has_more", False)


def send(board, dest, body, items, key, parent=None, *, progress=None, footer=None):
    text = safe_text(body)
    me, _ = verify(board, dest)
    ids, links = artifacts.upload(board, dest["cid"], items, key)
    if links:
        text += "\n\n" + "\n".join(links)
        verify(board, dest)
    sent = board.post(
        dest["cid"],
        with_footer(text, footer),
        reply_to=parent,
        attachments=ids,
        progress=progress,
        request_id="t3s-" + key,
    )
    if (
        any(
            sent["sender"][k] != me[k]
            for k in ("id", "external_id", "role", "identity_type")
        )
        or sent["channel_id"] != dest["cid"]
        or sent["reply_to"] != parent
        or ("root" in dest and sent["thread_id"] != dest["root"])
    ):
        raise Problem(
            "Guest delivery could not be verified. Check the conversation before retrying."
        )
    return sent


def publish(board, state, tid, args, body):
    """One local lock covers opt-in, posting, and saving the confirmed receipt."""
    routes = state["routes"]
    route = routes.get(tid)
    checkpoint, _ = snapshot(tid, route)
    me, channels = verify(board, route)
    command = args.command
    dest = target(channels, getattr(args, "channel", None), checkpoint, route)
    parent = None
    progress = None
    if command == "start":
        if route:
            if route["cid"] != dest["cid"]:
                raise Problem(
                    "This thread is already shared. Stop it before changing channels."
                )
            return route
        title = safe_text(args.title)
        if len(title) > 100 or any(c in title for c in "\n\r@[]*<>"):
            raise Problem("Choose a short plain task title without mentions.")
        label = dest["channel"].removeprefix("prj-").replace("-", " ")
        body = f"**{label} · {title}**\n\n{safe_text(body)}"
    elif command != "post":
        if not route:
            raise Problem("This thread is private. Start sharing it first.")
        dest = route
        parent = route["root"]
        if command in ("result", "handoff"):
            body = f"**{command.title()}**\n\n{safe_text(body)}"
    if getattr(args, "reply_to", None) is not None:
        row = by_seq(board, dest, args.reply_to)
        parent = row["id"]
    items = artifacts.prepare(args.file)
    material = [(name, sha256(data).hexdigest()) for name, data in items]
    key = digest(me["id"], tid, dest["cid"], command, parent, body, material)
    if command == "start":
        pending = state.setdefault("pending", {})
        if tid not in pending:
            cursor = board.activity_page(limit=1)["next_cursor"]
            pending[tid] = {
                "key": key,
                "nonce": secrets.token_hex(16),
                "cursor": cursor,
                "progress": watching(),
            }
        attempt = pending[tid]
        if attempt.get("progress", True):
            progress = {"state": "running", "label": "Started a T3 task"}
        if attempt["key"] != key:
            raise Problem(
                "A previous start was interrupted. Check the channel and retry unchanged or stop."
            )
        key = digest(key, attempt["nonce"])
    else:
        key = digest(key, checkpoint.get("run"))
    footer = None
    if command == "start" or parent is not None:
        # A retry must reuse the exact same bytes even if the T3 title changed.
        saved = state.setdefault("outgoing", {}).get(tid)
        if saved and saved["key"] == key:
            footer = saved["footer"]
        else:
            fallback = title if command == "start" else (route or {}).get("title", "")
            footer = thread_footer(tid, checkpoint, fallback)
            state["outgoing"][tid] = {"key": key, "footer": footer}
            save(state)  # Persist the start nonce and exact link before the first send.
    sent = send(board, dest, body, items, key, parent, progress=progress, footer=footer)
    if footer:
        del state["outgoing"][tid]
    if command == "start":
        if not any(r["listen"] for r in routes.values()):
            state["cursor"] = attempt["cursor"]
        elif state["cursor"] is not None:
            state["cursor"] = min(state["cursor"], attempt["cursor"])
        route = dict(
            **dest,
            origin=board.base_url,
            root=sent["id"],
            seq=sent["seq"],
            title=title,
            checkpoint=checkpoint,
            progress_run=checkpoint.get("run"),
            listen=not args.no_replies,
            after=sent["id"],
            generation=attempt["nonce"],
        )
        routes[tid] = route
        del pending[tid]
        return route
    return {
        "origin": board.base_url,
        "channel": dest["channel"],
        "seq": sent["seq"],
        "root": sent["id"],
    }


def close_share(state, tid):
    state["routes"].pop(tid, None)
    state.get("pending", {}).pop(tid, None)
    state.get("outgoing", {}).pop(tid, None)
    if not state["routes"]:
        state["cursor"] = None


def listen(board, state, tid, enabled):
    route = state["routes"].get(tid)
    if not route:
        raise Problem("This thread is private.")
    if enabled == route["listen"]:
        return
    if enabled:
        snapshot(tid, route)
        verify(board, route)
        cursor = board.activity_page(limit=1)["next_cursor"]
        if not any(r["listen"] for r in state["routes"].values()):
            state["cursor"] = cursor
        route["after"] = cursor
    route["listen"] = enabled
    route["generation"] = secrets.token_hex(16)


def ask(board, state, tid, title, description, options):
    """Offer the guest's owner a decision in the board's Tasks panel. Never answer it."""
    route = state["routes"].get(tid)
    if not route:
        raise Problem("This thread is private.")
    snapshot(tid, route)
    me, _ = verify(board, route)
    title, description = safe_text(title), safe_text(description)
    choices = [
        {"id": f"option{i}", "label": safe_text(label)}
        for i, label in enumerate(options)
    ]
    key = "t3s-" + digest(me["id"], route["root"], title, description, choices)
    task = board.put_task(
        key,
        title,
        description=description,
        channel_id=route["cid"],
        anchor_id=route["root"],
        options=choices,
        notify=False,
    )
    if (
        task["agent"]["id"] != me["id"]
        or task["anchor_id"] != route["root"]
        or task["channel_id"] != route["cid"]
        or task["key"] != key
    ):
        raise Problem("The task receipt could not be verified.")
    return task
