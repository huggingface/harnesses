"""Install-time and guest setup checks. Intercept every HTTP call before transport."""

import json
import stat
from unittest.mock import Mock

import httpx
import pytest

from t3_share import cli, sharing


ORIGIN = "https://board.example.org:8443"
CONFIGURE = ["configure", ORIGIN + "/", "--guest", "@dev-t3", "--owner", "dev"]


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(sharing, "HOME", tmp_path / "new home" / "share")
    monkeypatch.delenv("T3CODE_THREAD_ID", raising=False)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", Mock(return_value="fixture-only"))
    me = {
        "identity_type": "agent",
        "role": "guest",
        "id": 27,
        "external_id": "dev-t3",
        "owner": {"id": 5, "identity_type": "user", "external_id": "dev"},
        "permissions": {"post": True},
    }
    channel = dict(id=14, name="work", kind="private", member=True, archived=False)
    requests = []

    def respond(request):
        requests.append(str(request.url))
        assert request.method == "GET"
        assert request.headers["authorization"] == "Bearer fixture-only"
        assert str(request.url) == ORIGIN + request.url.path
        if request.url.path == "/v1/me":
            return httpx.Response(200, json=me)
        assert request.url.path == "/v1/channels"
        return httpx.Response(
            200,
            json={
                "channels": [
                    channel,
                    dict(channel, id=15, name="other", member=False),
                ]
            },
        )

    monkeypatch.setattr(
        httpx, "HTTPTransport", lambda **kw: httpx.MockTransport(respond)
    )
    return me, requests


def test_new_home_status_without_access(local, capsys):
    assert cli.main(["status", "--all"]) == 0
    assert "Sharing is off" in capsys.readouterr().out
    assert cli.main(["channels"]) == 1
    assert "configure" in capsys.readouterr().err
    assert cli.main(["watch"]) == 1
    assert not local[1] and not cli.getpass.getpass.called
    assert not (sharing.HOME / "guest.json").exists()


def test_configure_private_verified_guest_once(local, capsys):
    assert cli.main(CONFIGURE) == 0
    path = sharing.HOME / "guest.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(sharing.HOME.stat().st_mode) == 0o700
    assert json.loads(path.read_text()) == dict(
        origin=ORIGIN,
        handle="dev-t3",
        agent=27,
        owner=5,
        token="fixture-only",
        channels={"work": 14},
    )
    assert cli.main(CONFIGURE) == 1
    assert cli.getpass.getpass.call_count == 1
    assert local[1] == [ORIGIN + "/v1/me", ORIGIN + "/v1/channels"]
    assert cli.main(["check", "work"]) == 0
    assert cli.main(["check", "other"]) == 1
    local[0]["owner"]["id"] = 6
    assert cli.main(["check", "work"]) == 1
    captured = capsys.readouterr()
    assert "fixture-only" not in captured.out + captured.err
    assert not (sharing.HOME / "state.json").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"identity_type": "user"},
        {"role": "member"},
        {"external_id": "other"},
        {"owner": None},
        {"owner": {"identity_type": "user", "id": 6, "external_id": "other"}},
        {"permissions": {"post": False}},
    ],
)
def test_configure_rejects_wrong_identity(local, changes, capsys):
    local[0].update(changes)
    assert cli.main(CONFIGURE) == 1
    assert not (sharing.HOME / "guest.json").exists()
    assert local[1] == [ORIGIN + "/v1/me"]
    captured = capsys.readouterr()
    assert "fixture-only" not in captured.out + captured.err


@pytest.mark.parametrize(
    "url",
    [
        "http://board.example.org",
        ORIGIN + "/?invite=example",
        ORIGIN + "/#channel",
        "https://user@board.example.org",
        ORIGIN + "/path",
        "https://board.example.org:65536",
    ],
)
def test_invalid_origin_fails_before_prompt(local, url):
    assert cli.main(["configure", url, *CONFIGURE[2:]]) == 1
    assert not local[1] and not cli.getpass.getpass.called


def test_refuse_noninteractive_and_existing_files(local, monkeypatch):
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    assert cli.main(CONFIGURE) == 1
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    (sharing.HOME / "guest.json").symlink_to("missing")
    assert cli.main(CONFIGURE) == 1
    assert not local[1] and not cli.getpass.getpass.called


def test_listener_lock(local):
    assert not sharing.watching()
    with sharing.lock("watch.lock", nonblocking=True):
        assert sharing.watching()
    assert not sharing.watching()
