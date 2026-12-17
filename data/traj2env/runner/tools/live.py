"""Check the private deployment with the signed-in user's credentials."""

import re
import sys
from pathlib import Path

import httpx
from huggingface_hub import HfApi, get_token

space = "burtenshaw/agent-artifacts"
info = HfApi(endpoint="https://huggingface.co").space_info(space)
assert info.private and info.sdk == "static"
print(info.id, info.runtime.stage, info.sha)
base = "https://burtenshaw-agent-artifacts.static.hf.space"
for path in (
    "/",
    "/?p=atlas.html",
    "/atlas.html",
    "/atlas/snapshot.json",
    "/atlas/results.md",
    "/atlas/generation.csv",
    "/atlas/evaluation.csv",
    "/atlas/environments.csv",
    "/atlas/scores.csv",
    "/atlas/usage.csv",
    "/atlas/dashboard.zip",
    *(
        ("/atlas/audit.json", "/atlas/report.zip")
        if Path("private/publication/atlas/report.zip").exists()
        else ()
    ),
    *(
        ("/atlas/environments.zip",)
        if Path("private/publication/atlas/environments.zip").exists()
        else ()
    ),
):
    r = httpx.get(
        base + path,
        headers={"Authorization": "Bearer " + get_token(), "Cache-Control": "no-cache"},
        follow_redirects=path.endswith(".zip"),
        timeout=25,
    )
    local = path if not path.startswith("/?") and path != "/" else "/atlas.html"
    raw = r.content
    if local.endswith(".html"):
        raw = re.sub(
            rb"(<head>)<script>window[.]huggingface=[^<]*</script>",
            rb"\1",
            raw,
            count=1,
        )
    same = Path("private/publication" + local).read_bytes() == raw
    print(
        path,
        r.status_code,
        len(r.content),
        r.headers.get("content-type"),
        same,
        flush=True,
    )
    if r.status_code != 200 or not same:
        sys.exit(1)
