"""Share T3 threads on msgboard as your guest agent. Supply messages on stdin."""

import argparse
import getpass
import json
import os
import sys
import warnings

from msgboard.client import BoardError

from . import sharing as s, worker


def parser():
    p = argparse.ArgumentParser(
        prog="t3-share", description=__doc__, allow_abbrev=False
    )
    add = p.add_subparsers(dest="command", required=True).add_parser
    setup = add(
        "configure",
        allow_abbrev=False,
        help="connect your existing guest agent from a private terminal",
        description="Verify your existing guest and save its token locally. Enter the token only at the hidden prompt.",
    )
    setup.add_argument(
        "board", help="HTTPS board origin, such as https://board.example.org"
    )
    setup.add_argument("--owner", required=True, help="your human handle")
    setup.add_argument("--guest", required=True, help="your guest agent's handle")
    for cmd in ("status", "stop"):
        add(cmd, allow_abbrev=False).add_argument("--all", action="store_true")
    for cmd in ("channels", "guide"):
        add(cmd)
    add("watch", help="listen in the foreground for shared threads until Ctrl-C")
    add("recap").add_argument("--before", type=int, metavar="SEQ")
    for cmd in ("check", "read", "doc", "members"):
        sub = add(cmd)
        sub.add_argument("channel", nargs="?")
        if cmd == "read":
            sub.add_argument("--thread", type=int, metavar="SEQ")
            sub.add_argument("--before", type=int, metavar="SEQ")
    for cmd, arg in [("search", "query"), ("download", "attachment")]:
        sub = add(cmd)
        sub.add_argument(arg)
        sub.add_argument("--channel")
    for cmd in ("post", "start", "update", "result", "handoff"):
        sub = add(cmd, allow_abbrev=False)
        if cmd in ("post", "start"):
            sub.add_argument("channel", nargs="?")
        if cmd == "start":
            sub.add_argument("--title", required=True)
            sub.add_argument("--no-replies", action="store_true")
        else:
            sub.add_argument("--reply-to", type=int, metavar="SEQ")
        sub.add_argument("--file", action="append", default=[], metavar="PATH")
    sub = add("react", allow_abbrev=False)
    sub.add_argument("seq", type=int)
    sub.add_argument("emoji")
    sub.add_argument("--remove", action="store_true")
    add("listen").add_argument("mode", choices=("on", "off"))
    sub = add("ask", allow_abbrev=False)
    sub.add_argument("--title", required=True)
    sub.add_argument("--option", action="append", default=[])
    return p


def configure(args):
    origin = s.board_origin(args.board)
    path = s.HOME / "guest.json"
    with s.locked() as state:
        if os.path.lexists(path):
            raise s.Problem("A guest is already configured. Leaving it unchanged.")
        if any(state.get(key) for key in ("routes", "jobs", "pending", "outgoing")):
            raise s.Problem(
                "Existing shares need their original guest. Restore it first."
            )
    if not sys.stdin.isatty():
        raise s.Problem("Run configure in your own interactive terminal.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        token = getpass.getpass(f"Existing guest token for {origin} (hidden): ").strip()
    if not token or any(c.isspace() for c in token):
        raise s.Problem("Expected an existing guest token.")
    with s.connect(origin, token) as board:
        me = s.identity(board)
        if me["external_id"] != args.guest.removeprefix("@") or me["owner"].get(
            "external_id"
        ) != args.owner.removeprefix("@"):
            raise s.Problem("The guest or owner handle does not match. Nothing saved.")
        channels = s.memberships(board)
    record = dict(
        origin=origin,
        token=token,
        handle=me["external_id"],
        agent=me["id"],
        owner=me["owner"]["id"],
        channels=channels,
    )
    # Never overwrite a credential, even if another setup finished during the prompt.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(record, f)
    print(f"Configured @{me['external_id']} on {origin}. Sharing is off.")
    if not channels:
        print("Ask the channel manager to add your guest before sharing.")


def describe(route):
    info = f"#{route['channel']} #{route['seq']}"
    if route.get("origin"):
        info += f"  {route['origin']}/#msg/{route['root']}"
    if "title" in route:
        replies = "off"
        if route["listen"]:
            replies = "on" if s.watching() else "waiting for t3-share watch"
        info += f"  {route['title']}  (automatic replies {replies})"
    print(info)


def show(board, rows):
    for row in rows:
        sender = row["sender"]["external_id"]
        files = [
            a if isinstance(a, str) else a["id"] for a in row.get("attachments", [])
        ]
        print(f"#{row['seq']} @{sender}  {board.base_url}/#msg/{row['id']}")
        print(row.get("body", row.get("snippet", ""))[:10000])
        if files:
            print("Files", *files)
        for group in row.get("reactions", []):
            print(group["emoji"], *["@" + a["external_id"] for a in group["by"]])


def history(board, dest, root, before):
    rows, more = s.discussion(
        board, dest, root, limit=100 if root else 30, before=before
    )
    if more and rows:
        print(f"Earlier messages available. Repeat with --before {rows[0]['seq']}.")
    show(board, rows)


def controls(args):
    with s.locked() as state:
        routes = state["routes"]
        tid = None if args.all else s.thread_id()
        if args.command == "stop":
            if args.all:
                state.update(routes={}, pending={}, outgoing={}, cursor=None)
            else:
                s.close_share(state, tid)
            print("Sharing stopped. Existing board messages are unchanged.")
            return
        selected = (
            list(routes.values())
            if args.all
            else [routes[tid]]
            if tid in routes
            else []
        )
        if not selected:
            print("Sharing is off.")
            if tid:
                if tid in state.get("pending", {}):
                    print(
                        "An earlier start has no confirmed receipt. Check the channel before retrying."
                    )
                checkpoint, _ = s.snapshot(tid)
                channel = s.default_channel(checkpoint)
                if channel:
                    print(f"Project default #{channel}")
        for route in selected:
            describe(route)
        if selected and state.get("error"):
            print(f"Listener needs attention ({state['error']}).")


def read(board, args, state):
    cmd = args.command
    tid = os.environ.get("T3CODE_THREAD_ID")
    route = state["routes"].get(tid)
    me, channels = s.verify(board)
    handle = me.get("display_name") or me["external_id"]
    if cmd == "guide":
        guide = board._request("GET", "/guide").text
        marker = "## Workspace guidelines"
        if marker not in guide:
            raise s.Problem(
                "No workspace guidelines were returned. Check the board guide."
            )
        s.atomic(s.HOME / "workspace-guide.md", guide)
        print(marker + guide.split(marker, 1)[1])
        return
    if cmd == "channels":
        print("Verified guest", "@" + handle, "(" + me["external_id"] + ")")
        for name in sorted(channels):
            print("#" + name)
        return
    if cmd == "recap":
        if not route:
            raise s.Problem("This thread is private.")
        s.snapshot(tid, route)
        s.verify(board, route)
        describe(route)
        history(board, route, route["root"], args.before)
        return
    checkpoint = s.snapshot(tid, route)[0] if tid and not args.channel else None
    dest = s.target(channels, args.channel, checkpoint, route)
    cid = dest["cid"]
    if cmd == "check":
        print(f"Verified @{handle} (guest agent) in #{dest['channel']}. No post sent.")
    elif cmd == "read":
        root = None
        if args.thread is not None:
            row = s.by_seq(board, dest, args.thread)
            root = row["thread_id"] or row["id"]
        history(board, dest, root, args.before)
    elif cmd == "search":
        show(
            board,
            [
                r
                for r in board.search(args.query, channel=cid)["messages"]
                if r["channel_id"] == cid
            ],
        )
    elif cmd == "members":
        for row in board.members(cid):
            print(
                "@" + row["external_id"],
                row.get("display_name", ""),
                row.get("identity_type", ""),
            )
    elif cmd == "doc":
        print(board.doc(cid)["body"])
    elif cmd == "download":
        print(s.artifacts.download(board, cid, args.attachment))


def execute(args):
    cmd = args.command
    if cmd == "configure":
        return configure(args)
    if cmd in ("status", "stop"):
        return controls(args)
    if cmd == "watch":
        s.guest()
        return worker.run()
    if cmd in ("start", "post", "update", "handoff", "result", "ask"):
        tid = s.thread_id()
        if sys.stdin.isatty():
            raise s.Problem("Supply the team-facing message on standard input.")
        body = sys.stdin.read(12001).strip()
        s.safe_text(body)
        with s.client() as board, s.locked() as state:
            s.require_local_turn(state, tid)
            if cmd == "ask":
                task = s.ask(board, state, tid, args.title, body, args.option)
                print(f"{board.base_url}/#tasks/{task['id']}")
                return
            receipt = s.publish(board, state, tid, args, body)
        describe(receipt)
        return
    if cmd in ("listen", "react"):
        tid = s.thread_id()
        with s.client() as board, s.locked() as state:
            s.require_local_turn(state, tid)
            route = state["routes"].get(tid)
            if not route:
                raise s.Problem("This thread is private.")
            if cmd == "listen":
                s.listen(board, state, tid, args.mode == "on")
            else:
                s.snapshot(tid, route)
                s.verify(board, route)
                message = s.by_seq(board, route, args.seq)
                (board.unreact if args.remove else board.react)(
                    route["cid"], message["id"], args.emoji
                )
        describe(route)
        return
    with s.locked() as state:
        pass
    with s.client() as board:
        read(board, args, state)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        execute(args)
        return 0
    except KeyboardInterrupt:
        return 130
    except (s.Problem, s.observer.IneligibleThread) as exc:
        print(str(exc), file=sys.stderr)
    except BoardError as exc:
        print(
            f"Board error (HTTP {exc.status}). Verify access and check delivery before retrying.",
            file=sys.stderr,
        )
    except Exception as exc:
        print(
            f"Unable to confirm this operation ({type(exc).__name__}). Check status before retrying.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
