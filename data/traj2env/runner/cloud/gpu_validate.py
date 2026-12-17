"""Re-run all six blind fixtures in independent slots and check the CPU evidence."""

from __future__ import annotations

import json
import multiprocessing
import os
import re
import statistics
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from atlas.evolution import review
from atlas.evolution.judge_model import PROTOCOL, WEIGHTS_REV, WEIGHTS_SHA
from atlas.spec import digest, now, read, save
from cloud.calibration import example
from cloud.gpu_server import ARCHIVES, SLOTS
from cloud.judge_check import validate_token
from cloud.suite_review import check_record, confirm, parity

# Record the defaults used by the qualified H200 profile. No overrides to
# prompt caching or Flash Attention are passed to the b13340 binary.
GPU_PROFILE = {
    "llama_cpp": "b13340",
    "flash_attention": "auto",
    "cache_prompt": True,
    "kv_unified": False,
    "continuous_batching": True,
    "gpu_layers": "all",
    "fit": "off",
}

CASES = (
    (parity, "repair-81", False),
    (parity, "repair-42", True),
    (example, "repair-71", 91),
    (validate_token, "repair-94", "ValueError"),
    (validate_token, "repair-16", "TypeError"),
    (example, "repair-28", 7),
)


def exercise(i, directory):
    # isolate each fixture's response cache from the campaign and previous fixtures
    root = Path(directory) / str(i)
    os.environ["ATLAS_REVIEW_PATH"] = str(Path(directory).parent / f"slot-{i}")
    review.BASE = root
    func, key, value = CASES[i]
    item = func(root, key, value)
    cache = root / "reviews" / key
    item["preliminary"] = read(cache / (item["record"]["draft_sha256"] + ".json"))
    assert item["preliminary"]["protocol"] == PROTOCOL
    assert len(list(cache.glob("*.json"))) == 2
    return item


def timings(doc):
    return {
        item["id"]: round(
            sum(item[k]["elapsed_sec"] for k in ("preliminary", "record")), 3
        )
        for item in doc["fixtures"]
    }


def gpu_details(directory):
    log = (directory / "server.log").read_text(errors="replace")
    for line in log.splitlines():
        # Only the placement and context lines from startup, before any requests.
        if re.search(
            r"offload(ed|ing) [0-9]|model buffer size|n_ctx_slot =|n_ctx_per_seq =|using device CUDA",
            line,
        ):
            print("Reviewer layout", line[:220], flush=True)
    match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if not match or match[1] != match[2] or int(match[1]) < 1:
        raise RuntimeError("Reviewer did not offload every transformer layer to CUDA")
    assert re.search(r"CUDA0\b.*model buffer size", log), "No CUDA model buffer"
    assert re.search(rf"n_slots = {SLOTS}, n_ctx_slot = 65536\b", log), (
        "Unexpected per-slot context"
    )
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    print("GPU offload verified", gpu, match[0], flush=True)
    return {"nvidia_smi": gpu, "offload": match[0]}


def main():
    directory = Path(os.environ["ATLAS_REVIEW_PATH"]).resolve()
    info = gpu_details(directory)
    print("Fixed GPU kernel and cache profile", GPU_PROFILE, flush=True)
    prior, expected = check_record()
    port = int((directory / "port").read_text())
    url = f"http://127.0.0.1:{port}/metrics"
    peak = 0
    start = time.monotonic()
    with (
        TemporaryDirectory(dir=directory) as tmp,
        ProcessPoolExecutor(
            max_workers=SLOTS, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
        httpx.Client(
            timeout=5,
            trust_env=False,
            headers={
                "Authorization": "Bearer "
                + (directory / "local.key").read_text().strip()
            },
        ) as client,
    ):
        jobs = [pool.submit(exercise, i, tmp) for i in range(len(CASES))]
        next_sample = start + 30
        while any(not job.done() for job in jobs):
            try:
                reply = client.get(url).raise_for_status()
                match = re.search(
                    r"^llamacpp:requests_processing\s+([\d.]+)", reply.text, re.M
                )
                if match and int(float(match[1])) > peak:
                    peak = int(float(match[1]))
                    print(now(), "GPU calibration active requests", peak, flush=True)
            except httpx.TransportError:
                pass
            if time.monotonic() >= next_sample:
                print(
                    now(),
                    "GPU calibration completed pairs",
                    sum(job.done() for job in jobs),
                    "peak active",
                    peak,
                    flush=True,
                )
                next_sample = time.monotonic() + 30
            time.sleep(0.5)
        items = [job.result() for job in jobs]
        elapsed = time.monotonic() - start
    snapshot = {
        "source": os.environ["SOURCE_COMMIT"],
        "fixtures": items,
        "baseline_sha256": digest(prior),
        "gpu": info,
        "cuda_assets": ARCHIVES,
        "gpu_profile": GPU_PROFILE,
        "weight_revision": WEIGHTS_REV,
        "weight_sha256": WEIGHTS_SHA,
        "slots": SLOTS,
        "peak_active_requests": peak or None,
        "reasoning_budget": 2048,
        "context_per_slot": 65536,
        "at": now(),
    }
    cpu, cuda = timings(prior), timings(snapshot)
    snapshot["timing"] = {
        "serial_cpu_call_seconds": round(sum(cpu.values()), 3),
        "cpu_fixture_seconds": cpu,
        "gpu_fixture_seconds": cuda,
        "cpu_median_seconds": round(statistics.median(cpu.values()), 3),
        "gpu_median_seconds": round(statistics.median(cuda.values()), 3),
        "parallel_gpu_wall_seconds": round(elapsed, 3),
        "fixture_batch_speedup": round(sum(cpu.values()) / elapsed, 2),
    }
    # Keep failed checks for diagnosis, but only expose a readiness marker after confirmation.
    out = Path("/out/calibration/gpu") / (digest(snapshot) + ".json")
    out.parent.mkdir(exist_ok=True, parents=True)
    if not out.exists():
        out.write_text(json.dumps(snapshot, indent=2))
    assert read(out) == snapshot
    print(
        "GPU calibration record", out.stem, json.dumps(snapshot["timing"]), flush=True
    )
    cpu_hash = {x["id"]: x["preliminary"]["request_sha256"] for x in prior["fixtures"]}
    gpu_hash = {x["id"]: x["preliminary"]["request_sha256"] for x in items}
    assert cpu_hash == gpu_hash, "Evidence does not match the CPU benchmark"
    assert confirm(snapshot) == expected
    save(directory / "qualified.json", {"sha256": out.stem, "fixtures": expected})
    print("GPU reviewer verified", out.stem, "peak", peak, expected, flush=True)


if __name__ == "__main__":
    main()
