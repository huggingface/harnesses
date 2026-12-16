"""Transfer explicitly selected files between a T3 thread and its msgboard channel."""

import hashlib
import mimetypes
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

MAX_FILES = 6
MAX_BYTES = 8 * 1024 * 1024
_IMAGES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif"}
_HTML = {".html", ".htm"}
_TEXT = _HTML | set(".txt .md .csv .tsv .json .jsonl .ipynb .yaml .yml .toml .xml .log".split())
_TYPES = (
    _IMAGES
    | _TEXT
    | set(".pdf .parquet .xlsx .docx .pptx .odt .ods .odp .wav .mp3 .mp4 .webm".split())
)
_ATTACHMENT = re.compile(r"att_[A-Za-z0-9_-]{1,80}")
_PRIVATE = re.compile(
    r"(?i)(?:^|[ ._-])(?:auth|config|credentials?|secrets?|tokens?|passwords?|"
    r"cookies?|connection|guest|session|id_rsa|id_ed25519|api[_-]?key)(?:$|[ ._-])"
)
_SECRET = re.compile(
    rb"""(?ix)-----BEGIN[ A-Z]*PRIVATE[ ]KEY-----|\bbearer\s+\S+|
    \b(?:fbt_|hf_|gh[pousr]_|github_pat_|sk-|xox[baprs]-|AKIA|ASIA)[a-z0-9_.-]{12,}|
    (?:password|passphrase|api[_ -]?key|secret|token|access[_ -]?key|private[_ -]?key)
    ["']?\s*[:=]\s*\S"""
)
_PREFIX = (
    '<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="'
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "font-src data:; img-src data: blob:; media-src data: blob:; base-uri 'none'; "
    "form-action 'none'\">"
).encode()


def _extension(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _.-]{0,119}", name):
        raise ValueError("Use a short ASCII filename without special characters.")
    ext = Path(name).suffix.lower()
    if ext not in _TYPES or _PRIVATE.search(name):
        raise ValueError("Unsupported or private filename.")
    return ext


def _read(path, remaining):
    """Pin each directory while opening its child. Never follow a user-supplied link."""
    path = path.absolute()
    if sys.platform == "darwin" and path.parts[1] in {"tmp", "var"}:
        path = Path("/private", *path.parts[1:])
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:-1]:
            if (part.startswith(".") and part.lower() != ".t3") or part.lower() in {
                "userdata",
                "keychains",
                "t3-msgboard",
                "t3-share",
            }:
                raise ValueError(
                    "Choose a file outside private configuration and state directories."
                )
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        before = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > remaining:
            raise ValueError("Choose a regular file without links and keep the total within 8 MiB.")
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as file:
            if not os.path.samestat(before, os.fstat(fd)):
                raise ValueError("File changed before reading.")
            data = file.read(remaining + 1)
            after = os.fstat(fd)
        if len(data) != before.st_size or before.st_ctime_ns != after.st_ctime_ns:
            raise ValueError("File changed while reading.")
        return data
    except OSError:
        raise ValueError("Could not read the selected file safely.") from None
    finally:
        os.close(directory)


def _batch(items):
    """Validate the entire batch before the first network request."""
    result, names = [], set()
    remaining = MAX_BYTES
    for item in items:
        if len(result) >= MAX_FILES:
            raise ValueError("Choose at most six attachments.")
        path = item if isinstance(item, Path) else None
        name, raw = (path.name, None) if path else item
        ext = _extension(name)
        if name.lower() in names:
            raise ValueError("Choose distinct attachment names.")
        names.add(name.lower())
        if path:
            raw = _read(path, remaining)
        if not isinstance(raw, bytes) or len(raw) > remaining:
            raise ValueError("Attachments must be bytes totaling at most 8 MiB.")
        if ext in _TEXT:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeError:
                raise ValueError("Text attachments must be UTF-8.") from None
            if "\x00" in text or _SECRET.search(raw):
                raise ValueError("Possible secret or binary data in a text attachment.")
            if ext in _HTML and not raw.startswith(_PREFIX):
                html = re.sub(r"^\s*<!doctype\s+html\s*>", "", text, count=1, flags=re.I)
                raw = _PREFIX + html.encode()
        remaining -= len(raw)
        if remaining < 0:
            raise ValueError("Attachments including the HTML policy must fit within 8 MiB.")
        result.append((name, raw))
    return result


def prepare(paths):
    """Snapshot explicit file paths. No globbing, recursion, or implicit outbox."""
    return _batch(Path(p).expanduser() for p in paths)


def upload(board, cid, items, key):
    """Upload a prepared batch and return attachment IDs and Markdown for the caller's post."""
    ids, links = [], []
    for name, raw in _batch(items):
        digest = hashlib.sha256(raw).hexdigest()
        unique = hashlib.sha256(f"{cid}/{key}/{name}/{digest}".encode()).hexdigest()
        info = board.upload(
            cid,
            raw,
            filename=name,
            upload_id=f"t3-{unique}",
            content_type=mimetypes.guess_type(name)[0] or "application/octet-stream",
        )
        att = info["id"]
        if (
            not _ATTACHMENT.fullmatch(att)
            or info["channel_id"] != cid
            or info["state"] != "ready"
            or info["filename"] != name
            or info["sha256"] != digest
            or info["size"] != len(raw)
        ):
            raise ValueError("Attachment upload verification failed.")
        ids.append(att)
        ext = Path(name).suffix.lower()
        prefix = "!" if ext in _IMAGES else ""
        label = f"Open interactive report · {name}" if ext in _HTML else name
        links.append(f"{prefix}[{label}](/v1/attachments/{att})")
    return ids, links


def download(board, cid, attachment_id):
    """Save one published attachment as untrusted data in a new private directory."""
    if not isinstance(attachment_id, str) or not _ATTACHMENT.fullmatch(attachment_id):
        raise ValueError("Expected an attachment ID.")
    info = board._request("GET", f"/attachments/{attachment_id}/info").json()
    if (
        info["id"] != attachment_id
        or info["channel_id"] != cid
        or info["state"] != "ready"
        or info["published"] is not True
        or type(info["size"]) is not int
        or not 0 <= info["size"] <= MAX_BYTES
    ):
        raise ValueError("Attachment is unavailable in this channel or exceeds 8 MiB.")
    _extension(info["filename"])
    data = board.download(attachment_id)
    if len(data) != info["size"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError("Attachment download verification failed.")
    path = Path(tempfile.mkdtemp(prefix="t3-attachment-")) / info["filename"]
    try:
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as file:
            file.write(data)
    except OSError:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
        raise
    return path
