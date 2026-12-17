"""Render a portable, offline snapshot of the Atlas matrix.

The caller is responsible for publishing it only to the intended audience.
Unknown fields (including prompt, raw output and error logs) are never embedded.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from urllib.parse import urlsplit

_ASSETS = Path(__file__).with_name("dashboard_assets")
_COLUMNS = {
    "cells": "id harness model",
    "seeds": "id title url before total",
    "generation": "id seed cell status reward url cost_usd reason verifier_url termination attempt attempt_requests interruption_url tool_calls source_writes rejected_actions missing_paths requests provider_responses rate_limits provider_errors prompt_tokens completion_tokens cached_tokens f2p_total f2p_passed p2p_total p2p_passed",
    "environments": "id seed cell status fingerprint url reason verifier_url provenance continuation_url rejection_url before total",
    "evaluation": "id seed env cell status reward cost_usd url reason verifier_url termination attempt attempt_requests interruption_url tool_calls source_writes rejected_actions missing_paths requests provider_responses rate_limits provider_errors prompt_tokens completion_tokens cached_tokens f2p_total f2p_passed p2p_total p2p_passed",
}
_CREDENTIAL = re.compile(
    r"(?<![A-Za-z0-9])(?:hf_|fbt_|sk-|Bearer\s+)[A-Za-z0-9_./+=-]{12,}", re.IGNORECASE
)


def _url(value: object) -> str:
    """Only allow explicit navigation to Hub pages or local artifact links."""
    if not isinstance(value, str) or not value:
        return ""
    if re.search(r"[\x00-\x20\\]", value) or _CREDENTIAL.search(value):
        return ""
    if value.startswith("//"):
        return ""
    try:
        url = urlsplit(value)
    except ValueError:
        return ""
    if url.scheme or url.netloc:
        if url.scheme != "https" or url.netloc.lower() not in {
            "huggingface.co",
            "hf.co",
            "www.huggingface.co",
        }:
            return ""
    elif not re.fullmatch(r"[A-Za-z0-9_./%#?=&+-]+", value):
        return ""
    if re.search(
        r"(?:^|&)(?:access_token|token|api_key|signature)=", url.query, re.IGNORECASE
    ):
        return ""
    return value


def _field(key, value):
    if key == "url" or key.endswith("_url"):
        return _url(value)
    if key in (
        "reward",
        "before",
        "total",
        "tool_calls",
        "attempt",
        "attempt_requests",
        "source_writes",
        "rejected_actions",
        "missing_paths",
        "requests",
        "provider_responses",
        "rate_limits",
        "provider_errors",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "f2p_total",
        "f2p_passed",
        "p2p_total",
        "p2p_passed",
    ) or key.endswith("_usd"):
        if value is None or isinstance(value, bool):
            return None
        try:
            n = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return n if math.isfinite(n) else None
    if isinstance(value, (str, int)):
        return _CREDENTIAL.sub("[redacted]", str(value))
    return None


def render(data: dict) -> str:
    """Return one HTML document, with no runtime package or network dependency."""
    snapshot = {
        k: _field(k, data.get(k))
        for k in (
            "updated_at",
            "source_url",
            "spent_usd",
            "reserved_usd",
            "budget_usd",
            "unreported_usd",
        )
    }
    for key in ("tasks_url", "report_url", "audit_url", "usage_url"):
        snapshot[key] = _url(data.get(key))
    snapshot["method_url"] = _url(
        data.get(
            "method_url",
            "https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/main/atlas/method.md",
        )
    )
    for group, fields in _COLUMNS.items():
        snapshot[group] = [
            {k: _field(k, row[k]) for k in fields.split() if k in row}
            for row in (data.get(group) or [])
        ]
    payload = (
        json.dumps(snapshot, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    html = (_ASSETS / "index.html").read_text(encoding="utf-8")
    for name in ("style.css", "ui.js"):
        html = html.replace(f"%%{name}%%", (_ASSETS / name).read_text(encoding="utf-8"))
    return html.replace("%%snapshot%%", payload)
