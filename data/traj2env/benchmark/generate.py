"""Generate one-file Atlas submissions via the Hugging Face Inference Providers router."""

import argparse
import asyncio
import hashlib
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from huggingface_hub import get_token

TASK = Path("tasks/uc6-template-atlas-cfde8c1a")
ENDPOINT = "https://router.huggingface.co/v1/chat/completions"
DRAWS = 5
SYSTEM = (
    "You are a Python developer repairing a single file in an offline environment. "
    "Return only the complete replacement for /app/app.py in one Python code block. "
    "Use the Python 3.12 standard library. Preserve the requested API. Do not edit the tests. "
    "Your replacement will be graded as submitted. You get one attempt."
)


def cohort(parser):
    parser.add_argument("--manifest", type=Path, default=Path("benchmark/cap64k/models.json"))
    args = parser.parse_args()
    snapshot = json.loads(args.manifest.read_text())
    settings = {"temperature": 0.6, "max_tokens": snapshot["max_tokens"], "stream": False}
    for model in snapshot["models"]:
        if "window_start" in snapshot and not (
            snapshot["window_start"] <= model["release_date"] <= snapshot["window_end"]
        ):
            raise ValueError(f"{model['model']} is outside the release window")
        if settings["max_tokens"] > model.get("max_completion_tokens", settings["max_tokens"]):
            raise ValueError(f"{model['model']} does not support this cap")
    return args, snapshot["models"], settings


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prompt():
    # The task instruction and these three agent-visible files are the entire input.
    parts = [(TASK / "instruction.md").read_text()]
    for name in ["README.md", "app.py", "test_app.py"]:
        text = (TASK / "environment/before" / name).read_text()
        parts.append(f"File /app/{name}\n{text}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def submission(text):
    # Discard model analysis and unwrap a single submitted file. Never repair its contents.
    text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("<think>"):
        return "", "empty"
    blocks = re.findall(
        r"(?ms)^[ \t]*```(?:python3?|py)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", text, re.I
    )
    if blocks:
        return blocks[0].rstrip() + "\n", "fenced"
    return (text + "\n", "plain") if text else ("", "empty")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def request_body(model, settings):
    route = f"{model['model']}:{model['provider']}"
    data = {"model": route, "messages": prompt(), **settings}
    if model["low_effort_supported"]:
        data["reasoning_effort"] = "low"
    return data


async def issue(client, model, number, out, settings):
    slot = f"{model['key']}-{number}"
    data = request_body(model, settings)
    route = data["model"]
    fingerprint = digest(json.dumps(data, sort_keys=True).encode())
    target = out / f"{slot}.json"
    code = out / f"{slot}.txt"
    if target.exists():
        previous = json.loads(target.read_text())
        if (
            previous["request_sha256"] != fingerprint
            or digest(code.read_bytes()) != previous["code_sha256"]
        ):
            raise ValueError(f"{slot} changed. Use a fresh output directory.")
        return
    start = datetime.now(UTC).isoformat()
    t = time.monotonic()
    try:
        response = await client.post(ENDPOINT, json=data)
        seconds = time.monotonic() - t
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        if choice.get("finish_reason") == "error" or result.get("error"):
            raise ValueError("provider error")
        text = choice["message"].get("content") or ""
        usage = result["usage"]
        source, encoding = submission(text)
        # A completed response without a file still consumes the model's attempt.
        receipt = dict(
            slot=slot,
            model=model["model"],
            route=route,
            draw=number,
            started_at=start,
            request_sha256=fingerprint,
            response_model=result.get("model"),
            provider=result.get("provider"),
            completion_id=result.get("id"),
            finish=choice.get("finish_reason"),
            seconds=round(seconds, 3),
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            cost_usd=usage.get("cost"),
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            extraction=encoding,
            code_sha256=digest(source.encode()),
        )
    except (httpx.HTTPError, KeyError, ValueError, IndexError, TypeError) as exc:
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        err = dict(
            slot=slot, route=route, started_at=start, error=type(exc).__name__, status=status
        )
        if type(exc) is ValueError and str(exc) == "provider error":
            err["error"] = "provider_error"
        with (out / "errors.jsonl").open("a") as f:
            print(json.dumps(err), file=f)
        print(err, flush=True)
        return
    code.write_text(source)
    save(target, receipt)
    print(
        slot,
        receipt["response_model"],
        receipt["provider"],
        receipt["finish"],
        receipt["output_tokens"],
        receipt["seconds"],
        encoding,
        flush=True,
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, choices=range(1, DRAWS + 1), default=1)
    parser.add_argument("--draws", type=int, choices=range(1, DRAWS + 1), default=DRAWS)
    args, models, settings = cohort(parser)
    args.output.mkdir(parents=True, exist_ok=True)
    token = get_token()
    if not token:
        raise SystemExit("Sign in with hf auth login first.")
    # Non-streaming routes can spend over 20 minutes generating a 64k response.
    timeout = httpx.Timeout(180, read=max(180, settings["max_tokens"] / 32))
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=timeout
    ) as client:

        async def series(model, first):
            for i in range(first, args.draws + 1, 2):
                await issue(client, model, i, args.output, settings)
                if not (args.output / f"{model['key']}-{i}.json").exists():
                    return False
            return True

        finished = await asyncio.gather(
            *(series(m, i) for i in (args.first, args.first + 1) for m in models)
        )
        if not all(finished):
            raise SystemExit("Incomplete series. Completed requests are cached.")


if __name__ == "__main__":
    asyncio.run(main())
