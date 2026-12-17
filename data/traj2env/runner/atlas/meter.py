"""Per-call reservations against a single SQLite spend ledger.

Only a trusted controller holds the Hub credential. A missing usage report
leaves the full call reserved, protecting the cap even across process restarts.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import uuid

import httpx

from .spec import BUDGET_USD, MODEL_IDS, ROOT, now, read, save

ROUTER = "https://router.huggingface.co/v1"
PROVIDER = "deepinfra"
DB = ROOT / "usage.sqlite"


def rates(update=True):
    p = ROOT / "rates.json"
    if update or not p.exists():
        r = httpx.get(ROUTER + "/models", timeout=30)
        r.raise_for_status()
        data = {
            m["id"]: next(
                (p for p in m.get("providers", []) if p["provider"] == PROVIDER), {}
            )
            for m in r.json()["data"]
            if m["id"] in MODEL_IDS.values()
        }
        if set(data) != set(MODEL_IDS.values()):
            raise ValueError("Missing model route")
        for model, v in data.items():
            if v.get("status") != "live" or not v.get("supports_tools"):
                raise ValueError("Route unavailable: " + model)
            if not (
                0 < v["pricing"]["input"] <= 0.2 and 0 < v["pricing"]["output"] <= 0.6
            ):
                raise ValueError("Review provider price change")
        save(p, data)
    return read(p)


@contextlib.contextmanager
def transaction(db=DB):
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, timeout=60)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=60000")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""CREATE TABLE IF NOT EXISTS calls (
    cid TEXT PRIMARY KEY, run TEXT, model TEXT, ts TEXT, finish TEXT, status TEXT, reserved REAL, usd REAL,
    prompt INTEGER, completion INTEGER, cached INTEGER, pricing TEXT, response_model TEXT)""")
        yield conn
        conn.commit()
    finally:
        conn.close()


def totals(run=None, db=DB):
    with transaction(db) as con:
        where = " WHERE run=?" if run else ""
        r = con.execute(
            """SELECT count(*) as requests,coalesce(sum(usd),0) as spent_usd,
       coalesce(sum(reserved),0) as reserved_usd,coalesce(sum(prompt),0) as prompt_tokens,
       coalesce(sum(completion),0) as completion_tokens,coalesce(sum(cached),0) as cached_tokens
       FROM calls"""
            + where,
            (run,) if run else (),
        ).fetchone()
        return dict(r)


class LimitReached(RuntimeError):
    pass


def reserve(run, model, provider, max_tokens, db=DB, cap=BUDGET_USD):
    p = provider["pricing"]
    assert model in MODEL_IDS.values() and provider["provider"] == PROVIDER
    assert 0 < max_tokens <= 32768 and 0 < cap <= BUDGET_USD
    # Use the entire provider context as the worst-case input size.
    bound = (provider["context_length"] * p["input"] + max_tokens * p["output"]) / 1e6
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("Invalid rate")
    cid = uuid.uuid4().hex
    with transaction(db) as con:
        consumed = con.execute(
            "SELECT coalesce(sum(usd+reserved),0) FROM calls"
        ).fetchone()[0]
        if db == DB:
            from .evolution.journal import hold

            # Keep USD 50 of the shared USD 500 ceiling available for HF Jobs.
            # The only paid runner is launched separately with a bounded timeout.
            consumed += hold() + 50
        if consumed + bound > cap:
            raise LimitReached("Experiment budget exhausted")
        con.execute(
            "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                cid,
                run,
                model,
                now(),
                None,
                "inflight",
                bound,
                0.0,
                None,
                None,
                None,
                json.dumps(p),
                None,
            ),
        )
        if db == DB and "--ts-" in run:
            from .evolution.journal import record

            record(con, cid)
    return cid


def settle(cid, status, usage=None, response_model=None, db=DB):
    with transaction(db) as con:
        row = con.execute("SELECT * FROM calls WHERE cid=?", (cid,)).fetchone()
        if not row or row["finish"]:
            raise ValueError("Unknown or already closed call")
        pricing = json.loads(row["pricing"])
        reserved = row["reserved"]
        usd = 0.0
        inp = out = cache = None
        if (
            usage
            and isinstance(usage.get("prompt_tokens"), int)
            and isinstance(usage.get("completion_tokens"), int)
        ):
            inp, out = usage["prompt_tokens"], usage["completion_tokens"]
            cache = min(
                inp,
                max(
                    0,
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    or 0,
                ),
            )
            usd = (
                (inp - cache) * pricing["input"]
                + cache * pricing.get("input_cache_read", pricing["input"])
                + out * pricing["output"]
            ) / 1e6
            if isinstance(usage.get("cost"), (float, int)) and usage["cost"] >= 0:
                usd = usage["cost"]
            if not 0 <= usd <= reserved:
                raise ValueError("Usage outside rate bounds")
            reserved = 0.0
        elif status in ("400", "401", "402", "403", "404", "413", "422", "429"):
            reserved = 0.0
        con.execute(
            "UPDATE calls SET status=?,finish=?,reserved=?,usd=?,prompt=?,completion=?,cached=?,response_model=? WHERE cid=?",
            (status, now(), reserved, usd, inp, out, cache, response_model, cid),
        )
        if db == DB and "--ts-" in row["run"]:
            from .evolution.journal import record

            record(con, cid)
    return usd
