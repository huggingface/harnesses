"""Static, offline-capable dashboard and a reversible companion tab on the original."""

import json
from pathlib import Path

from atlas.evolution.presentation import CELL_NAMES, DIR, GET, VIEW


def render(data, *, offline=False):
    ui = Path(__file__).with_name("ui")
    view, get = (DIR + "/", DIR + "/") if offline else (VIEW, GET)
    content = {key: data[key] for key in ("audit", "baseline", "trials", "variants")}
    content.update(
        performance=data["performance"],
        lengths=data["limit_analysis"]["by_model"],
        decisions=data["study"]["decisions"],
        has_pairs=bool(data["study"]["comparisons"]),
        names=CELL_NAMES,
        view=view,
        get=get,
        compute=data.get("compute"),
        image_replays=data["image_replays"],
    )
    blob = json.dumps(
        content, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    blob = blob.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    css = (ui / "style.css").read_text()
    markup = (
        (ui / "view.html").read_text().replace("@@VIEW@@", view).replace("@@GET@@", get)
    )
    app = (ui / "main.js").read_text()
    if offline:
        markup = markup.replace(
            'href="atlas/evolution/evidence.zip"', 'href="atlas/evolution/scores.csv"'
        ).replace("Full report ↓", "Scores ↓")
        app = app.replace('["Dashboard ↓","dashboard.zip"],', "").replace(
            ',["Dashboard ↓","dashboard.zip"]', ""
        )
    assert "</script>" not in app.lower() and "</style>" not in css.lower()
    body = f"""<div id="evo"></div>
<template id="evo-template"><style>{css}</style>{markup}</template>
<script id="evo-data" type="application/json">{blob}</script>
<script>{app}</script>"""
    head = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Atlas · Tasksmith evolution</title>
<link rel="icon" href="data:,"><style>body{margin:0;background:#f4f7f6}</style></head><body>"""
    return (head + body + "</body></html>").encode(), body


def integrate(original, body):
    """Keep the original landing view and avoid a second authenticated IP/iframe request."""
    old = original.decode()
    target = '<a href="#scores">Scores</a>'
    assert old.count(target) == old.count("</body>") == 1
    assert "evo-template" not in old
    addon = """<style>html.show-evolution body > *:not(#evo){display:none!important}
#open-evolution{display:inline-flex!important;color:#07634e;font-weight:650}
@media(max-width:680px){.header-inner{flex-wrap:wrap;height:auto;gap:8px;padding:10px 0}.header-inner nav{gap:12px;flex-wrap:wrap}.bar{height:auto}}
</style>"""
    button = '<a href="evolution.html" id="open-evolution">Evolution</a>'
    body = addon + body.replace('<div id="evo">', '<div id="evo" hidden>')
    new = old.replace(target, button + target).replace("</body>", body + "</body>")
    assert new.replace(body, "").replace(button, "") == old
    return new.encode()
