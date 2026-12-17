"""Grade cached one-shot submissions using the real Harbor Docker task."""

import argparse
import asyncio
import json
import symtable
from pathlib import Path
from uuid import uuid4

from harbor.agents.base import BaseAgent
from harbor.models.trial.config import TrialConfig
from harbor.trial.trial import Trial

from benchmark.generate import DRAWS, TASK, cohort, digest, request_body, save


class SubmissionAgent(BaseAgent):
    """Only copy the model's file across the host/container boundary."""

    def __init__(self, *, receipt_path, **kwargs):
        super().__init__(**kwargs)
        self.receipt = Path(receipt_path)

    @staticmethod
    def name():
        return "atlas-submission"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        meta = json.loads(self.receipt.read_text())
        code = self.receipt.with_suffix(".txt")
        if digest(code.read_bytes()) != meta["code_sha256"] or meta["route"] != self.model_name:
            raise ValueError("Submission or route differs from the original response.")
        if meta["extraction"] == "empty":
            # No final code. Leave the starting workspace unchanged.
            expected = digest((TASK / "environment/before/app.py").read_bytes())
        else:
            await environment.upload_file(code, "/workspace/app.py")
            expected = meta["code_sha256"]
        result = await environment.exec("sha256sum /app/app.py")
        if result.return_code or result.stdout.split()[0] != expected:
            raise RuntimeError("The submitted file did not reach the agent workspace.")
        context.metadata = {"completion_id": meta["completion_id"], "workspace_sha256": expected}
        context.n_input_tokens = meta["input_tokens"]
        context.n_output_tokens = meta["output_tokens"]
        context.cost_usd = meta["cost_usd"]


async def grade(receipt, jobs, semaphore):
    meta = json.loads(receipt.read_text())
    slot = meta["slot"]
    dest = jobs / "scores" / f"{slot}.json"
    checksum = json.loads(Path("validation.json").read_text())["harbor_task_checksum"]
    if dest.exists():
        old = json.loads(dest.read_text())
        if old["completion_id"] != meta["completion_id"] or old["task_checksum"] != checksum:
            raise RuntimeError(f"Stale result for {slot}")
        return collect(receipt, jobs / old["trial"], dest, checksum)
    # Resume grading without making another generation request or repeating a completed trial.
    for path in jobs.glob(f"atlas-{slot}-*/result.json"):
        result = json.loads(path.read_text())
        if (
            (result.get("agent_result") or {}).get("metadata", {}).get("completion_id")
            == meta["completion_id"]
            and result.get("reward_valid")
            and not result.get("exception_info")
        ):
            return collect(receipt, path.parent, dest, checksum)
    async with semaphore:
        name = f"atlas-{slot}-{uuid4().hex[:8]}"
        conf = TrialConfig.model_validate(
            {
                "task": {"path": TASK.resolve()},
                "trial_name": name,
                "trials_dir": jobs.resolve(),
                "agent": {
                    "import_path": "benchmark.grade:SubmissionAgent",
                    "model_name": meta["route"],
                    "skip_model_parsing": True,
                    "kwargs": {"receipt_path": str(receipt.resolve())},
                },
                "environment": {"type": "docker", "delete": True},
            }
        )
        print("start", name, flush=True)
        trial = await Trial.create(conf)
        await trial.run()
        collect(receipt, jobs / name, dest, checksum)


def collect(receipt, directory, dest, checksum):
    meta = json.loads(receipt.read_text())
    result = json.loads((directory / "result.json").read_text())
    folder = directory / "verifier"
    details = json.loads((folder / "reward-details.json").read_text())
    if (
        result["exception_info"]
        or not result["reward_valid"]
        or result["task_checksum"] != checksum
        or result["verifier_environment_mode"] != "separate"
    ):
        raise RuntimeError(f"Invalid trial, inspect {directory}")
    reward = result["verifier_result"]["rewards"]["reward"]
    if (
        details["evaluation_status"] != "graded"
        or reward != details["reward"]
        or reward not in (0, 1)
        or result["agent_result"]["metadata"]["completion_id"] != meta["completion_id"]
    ):
        raise RuntimeError(f"Missing or inconsistent verdict in {directory}")
    code = receipt.with_suffix(".txt").read_bytes()
    if digest(code) != meta["code_sha256"]:
        raise RuntimeError("The cached submission changed.")
    expected = digest(code or (TASK / "environment/before/app.py").read_bytes())
    if result["agent_result"]["metadata"]["workspace_sha256"] != expected:
        raise RuntimeError("The graded source differs from the submission.")
    failed = []
    if details.get("tests_parsed") == 25 and details["parse_status"] == "ok":
        passed = details["f2p_passed"] + details["p2p_passed"]
        failed = [
            line.partition(" FAILED")[0]
            for line in (folder / "test_output.log").read_text().splitlines()
            if line.startswith("test_app.py::") and " FAILED" in line
        ]
        if (passed == 25) != bool(reward) or len(failed) != 25 - passed:
            raise RuntimeError(f"Inspect verdict in {directory}")
    elif (
        details["exit_code"] == 2 and reward == 0 and details["parse_status"] == "fallback_exitcode"
    ):
        # Inspect the submitted module without importing untrusted code on the host.
        # The public tests import both of these symbols before running any checks.
        try:
            table = symtable.symtable(code.decode(), "app.py", "exec")
        except SyntaxError:
            passed = None
        else:
            required = {"TemplateSecurityError", "render_card_template"}
            missing = sorted(required.difference(table.get_identifiers()))
            output = (folder / "test_output.log").read_text()
            if not missing or "collected 0 items / 1 error" not in output:
                raise RuntimeError(f"Unexplained collection error in {directory}")
            meta["missing_exports"] = missing
            passed = None
    else:
        raise RuntimeError(f"Inspect incomplete collection in {directory}")
    save(
        dest,
        dict(
            **meta,
            task_checksum=checksum,
            trial=directory.name,
            harbor_id=result["id"],
            passed=passed,
            reward=reward,
            failed_tests=failed,
            verifier=details,
        ),
    )
    print("graded", meta["slot"], passed, reward, flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    args, models, settings = cohort(parser)
    (args.jobs / "scores").mkdir(exist_ok=True, parents=True)
    semaphore = asyncio.Semaphore(args.concurrency)
    files = []
    for model in models:
        fingerprint = digest(json.dumps(request_body(model, settings), sort_keys=True).encode())
        for i in range(1, DRAWS + 1):
            receipt = args.answers / f"{model['key']}-{i}.json"
            if (
                receipt.exists()
                and json.loads(receipt.read_text())["request_sha256"] != fingerprint
            ):
                raise ValueError(f"{receipt} does not match the selected manifest")
            files.append(receipt)
    results = await asyncio.gather(
        *(grade(p, args.jobs, semaphore) for p in files if p.exists()), return_exceptions=True
    )
    errors = [exc for exc in results if isinstance(exc, Exception)]
    if errors:
        raise ExceptionGroup("Trial errors", errors)
    if any(not p.exists() for p in files):
        raise SystemExit("Some provider requests are pending. Rerun to grade remaining answers.")


if __name__ == "__main__":
    asyncio.run(main())
