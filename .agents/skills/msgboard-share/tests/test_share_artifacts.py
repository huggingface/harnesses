"""The skill transfers explicit files only. Exercise the pinned SDK on loopback."""

import base64
import os
import tempfile
from unittest.mock import Mock

import pytest
from msgboard import cli
from msgboard.client import Client
from msgboard.local import ThreadedServer

from t3_share import artifacts


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    assert cli.main(["init", "--data-dir", str(tmp_path)]) == 0
    with ThreadedServer(tmp_path) as server:
        with Client(server.url, (tmp_path / "operator.token").read_text().strip()) as op:
            invite = op.create_invite("human", role="admin")
        with Client.join(server.url, invite["code"], "owner") as owner:
            ch = owner.create_channel("work", private=True)["id"]
            invite = owner.create_invite("agent", role="guest", channels=[ch])
            with Client.join(server.url, invite["code"], "t3") as agent:
                yield owner, agent, ch


def test_guest_upload_retry_and_private_download(board, tmp_path, monkeypatch):
    owner, guest, cid = board
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    script = b"<button>Start</button><script>document.title='report'</script>"
    preview, html, csv = [tmp_path / name for name in ("plot.png", "report.html", "scores.csv")]
    preview.write_bytes(png)
    html.write_bytes(b"<!DOCTYPE html>" + script)
    csv.write_bytes(b"score\n3")
    (tmp_path / "ignored.txt").write_text("Don't send")
    batch = artifacts.prepare([preview, str(html), csv])
    csv.write_bytes(b"local edit")
    ids, links = artifacts.upload(guest, cid, batch, "turn")
    assert artifacts.upload(guest, cid, batch, "turn") == (ids, links)
    image, report, data = ids
    assert links == [
        f"![plot.png](/v1/attachments/{image})",
        f"[Open interactive report · report.html](/v1/attachments/{report})",
        f"[scores.csv](/v1/attachments/{data})",
    ]
    with pytest.raises(ValueError, match="unavailable"):
        artifacts.download(guest, cid, data)  # Not yet published.
    guest.post(cid, "\n\n".join(links), attachments=ids)
    assert artifacts.upload(guest, cid, batch, "turn") == (ids, links)
    assert owner.download(image) == png
    raw = owner.download(report)
    assert raw.count(b"<!doctype html>") == 1
    assert b"default-src 'none'" in raw and b"script-src 'unsafe-inline'" in raw
    assert raw.endswith(script)
    assert raw == batch[1][1]
    with pytest.raises(ValueError, match="unavailable"):
        artifacts.download(guest, cid + 1, data)
    saved = artifacts.download(guest, cid, data)
    assert saved.name == "scores.csv" and saved.read_bytes() == b"score\n3"
    assert saved.stat().st_mode & 0o777 == 0o600
    assert saved.parent.stat().st_mode & 0o777 == 0o700
    assert csv.read_bytes() == b"local edit"
    monkeypatch.setattr(guest, "download", lambda _: b"score\n4")
    with pytest.raises(ValueError, match="verification"):
        artifacts.download(guest, cid, data)


def test_no_links_even_in_parent_or_directory_scans(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    file = folder / "chart.csv"
    file.write_text("x,y")
    linked_dir = tmp_path / "alias"
    linked_dir.symlink_to(folder)
    symlink = tmp_path / "alias.csv"
    symlink.symlink_to(file)
    for path in (linked_dir / file.name, symlink, folder, folder / "*.csv"):
        with pytest.raises(ValueError):
            artifacts.prepare([path])
    os.link(file, tmp_path / "hardlink.csv")
    with pytest.raises(ValueError):
        artifacts.prepare([file])


@pytest.mark.parametrize(
    "filename, contents",
    [
        (".env", b"hidden"),
        ("credentials.json", b"{}"),
        ("connection.json", b"{}"),
        (".config/settings.json", b"{}"),
        (".ssh/key.txt", b"private"),
        ("files.zip", b"archive"),
        ("report.md", b"-----BEGIN OPENSSH PRIVATE KEY-----"),
        ("chart.html", b'{"api_key":"hidden"}'),
        ("notes.txt", b"fbt_" + b"a" * 16 + b"." + b"b" * 43),
        ("debug.log", b"Authorization: Bearer abcdef1234"),
        ("report.csv", b"\x00\x01"),
        ("bad.html", b"\xff"),
    ],
)
def test_local_checks(tmp_path, filename, contents):
    path = tmp_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    with pytest.raises(ValueError):
        artifacts.prepare([path])


def test_validate_entire_batch_before_upload(tmp_path):
    board = Mock()
    items = [(f"{i}.txt", b"a") for i in range(7)]
    for batch in (
        items,
        [items[0], ("0.TXT", b"other")],
        [items[0], ("a.csv", b"x" * artifacts.MAX_BYTES)],
        [items[0], ("e.txt", b"password=guess")],
        [items[0], ("../bad.txt", b"data")],
    ):
        with pytest.raises(ValueError):
            artifacts.upload(board, 1, batch, "turn")
    board.upload.assert_not_called()
    report = tmp_path / "report.html"
    report.write_bytes(b"a" * artifacts.MAX_BYTES)
    with pytest.raises(ValueError, match="8 MiB"):
        artifacts.prepare([report])


def test_fail_closed_on_invalid_metadata():
    board = Mock()
    with pytest.raises(ValueError, match="attachment ID"):
        artifacts.download(board, 1, "https://example.invalid/att_abcd")
    board._request.assert_not_called()
    info = dict(id="att_x", channel_id=1, state="ready", published=True, size=1, sha256="wrong")
    board._request.return_value.json.return_value = dict(info, filename="../a.csv")
    with pytest.raises(ValueError):
        artifacts.download(board, 1, "att_x")
    board.download.assert_not_called()
    board.upload.return_value = dict(info, filename="a.csv")
    with pytest.raises(ValueError, match="verification"):
        artifacts.upload(board, 1, [("a.csv", b"1")], "turn")
