"""Exercise the local spending limit and proxy without real credentials or providers."""

import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import httpx
import pytest

from atlas import meter, proxy
from atlas.spec import MODEL_IDS

MODEL = MODEL_IDS["inkling"]
RATE = {
    "provider": "deepinfra",
    "context_length": 100000,
    "pricing": {"input": 0.1, "output": 0.3, "input_cache_read": 0.02},
}


def test_concurrent_reservations_do_not_oversubscribe(tmp_path):
    db = tmp_path / "meter.sqlite"

    def attempt(i):
        try:
            return meter.reserve(f"run-{i}", MODEL, RATE, 1000, db=db, cap=0.052)
        except meter.LimitReached:
            return None

    with ThreadPoolExecutor(10) as pool:
        calls = [x for x in pool.map(attempt, range(30)) if x]
    assert len(calls) == 5
    assert meter.totals(db=db)["reserved_usd"] == pytest.approx(5 * 0.0103)
    for cid in calls:
        meter.settle(cid, "transport_error", db=db)
    assert attempt("again") is None
    # Missing provider accounting holds the entire reservation across reopens.
    assert meter.totals(db=db)["reserved_usd"] == pytest.approx(0.0515)


def test_cost_and_cached_inputs(tmp_path):
    db = tmp_path / "meter.sqlite"
    reserve = partial(meter.reserve, "example", MODEL, RATE, 1500, db=db)
    usage = {
        "prompt_tokens": 1200,
        "completion_tokens": 500,
        "prompt_tokens_details": {"cached_tokens": 900},
    }
    cid = reserve()
    assert meter.settle(cid, "200", usage, db=db) == pytest.approx(
        (30 + 18 + 150) / 1e6
    )
    with pytest.raises(ValueError, match="already closed"):
        meter.settle(cid, "200", usage, db=db)
    assert meter.settle(
        reserve(), "200", {**usage, "cost": 0.0005}, db=db
    ) == pytest.approx(0.0005)
    meter.settle(reserve(), "429", db=db)
    totals = meter.totals("example", db=db)
    assert totals["spent_usd"] == pytest.approx(0.000698)
    assert totals["reserved_usd"] == 0
    assert totals["cached_tokens"] == 1800
    with pytest.raises(ValueError, match="outside rate bounds"):
        meter.settle(reserve(), "200", {**usage, "cost": 1000}, db=db)
    assert meter.totals("example", db=db)["reserved_usd"] > 0


def test_proxy_allows_only_selected_calls_and_stops_after_submission(
    monkeypatch, tmp_path
):
    db = tmp_path / "proxy.sqlite"
    monkeypatch.setattr(proxy, "reserve", partial(meter.reserve, db=db))
    monkeypatch.setattr(proxy, "settle", partial(meter.settle, db=db))
    seen = []
    local_secret = "mock-provider-key"

    def upstream(request):
        import json

        data = json.loads(request.content)
        seen.append(data)
        assert str(request.url) == meter.ROUTER + "/chat/completions"
        assert request.headers["authorization"] == "Bearer " + local_secret
        assert data["model"] == MODEL + ":deepinfra" and data["max_tokens"] == 32768
        assert data["temperature"] == 0.2 and "extras" not in data
        assert data["messages"][0]["content"] == "fixture"
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2},
            },
        )

    done = threading.Event()
    gateway = proxy.ModelProxy("case", MODEL, RATE, local_secret, done, limit=1)
    gateway.client.close()
    gateway.client = httpx.Client(transport=httpx.MockTransport(upstream))
    with gateway, httpx.Client(trust_env=False) as client:
        endpoint = gateway.url + "/chat/completions"
        auth = {"Authorization": "Bearer " + gateway.key}
        job = {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "fixture"}]}
            ],
            "tools": [{"function": {"name": "atlas_project"}}],
            "max_tokens": 1,
            "temperature": 1,
            "extras": "omit",
        }
        assert client.post(endpoint, json=job).status_code == 403
        for payload in (
            dict(job, model="other"),
            dict(job, tools=[]),
            dict(job, tools=[{"function": {"name": "ignored"}}]),
        ):
            assert client.post(endpoint, json=payload, headers=auth).status_code == 400
        assert (
            client.post(
                endpoint, json=dict(job, data=local_secret), headers=auth
            ).status_code
            == 403
        )
        assert (
            client.post(
                endpoint, json=dict(job, data=gateway.key), headers=auth
            ).status_code
            == 403
        )
        assert not seen
        assert client.post(endpoint, json=job, headers=auth).status_code == 200
        assert client.post(endpoint, json=job, headers=auth).status_code == 400
        assert "model_turn_limit" in gateway.errors
        done.set()
        assert (
            "Submission recorded" in client.post(endpoint, json=job, headers=auth).text
        )
        assert (
            "Submission recorded"
            in client.post(endpoint, json=dict(job, stream=True), headers=auth).text
        )
        assert len(seen) == 1 and gateway.final_acks == 2
    assert gateway.token is None
    assert meter.totals(db=db)["requests"] == 1


def test_unsupported_meter_rate(tmp_path):
    with pytest.raises(ValueError, match="Invalid rate"):
        meter.reserve(
            "r",
            MODEL,
            dict(RATE, context_length=float("inf")),
            1024,
            db=tmp_path / "meter.sqlite",
        )


def test_rate_limit_cannot_exceed_gateway_slot_count(monkeypatch, tmp_path):
    db = tmp_path / "limited.sqlite"
    monkeypatch.setattr(proxy, "reserve", partial(meter.reserve, db=db))
    monkeypatch.setattr(proxy, "settle", partial(meter.settle, db=db))
    calls = []

    def unavailable(request):
        calls.append(request.url)
        return httpx.Response(429, json={"error": "Busy"})

    gateway = proxy.ModelProxy(
        "limited", MODEL, RATE, "provider-fixture", threading.Event(), limit=1
    )
    gateway.client.close()
    gateway.client = httpx.Client(transport=httpx.MockTransport(unavailable))
    with gateway, httpx.Client(trust_env=False) as client:
        response = client.post(
            gateway.url + "/chat/completions",
            headers={"Authorization": "Bearer " + gateway.key},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "fixture"}],
                "tools": [{"function": {"name": "atlas_project"}}],
            },
        )
        assert response.status_code == 400
        assert gateway.errors == ["model_turn_limit"]
    assert len(calls) == 1
    assert meter.totals(db=db)["requests"] == 1
    assert meter.totals(db=db)["reserved_usd"] == 0
