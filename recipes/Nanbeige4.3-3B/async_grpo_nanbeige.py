# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train the pi LoRA with TRL's harness trainer and binary verifier rewards.

We preserve the order and repeats in train_tasks.txt. A missing verifier result
is unscored. TRL drops groups with no reward variation. Neither token count nor
tool count changes the reward.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
from functools import partial
import json
import logging
import math
import os
import pathlib
import re
import threading
import time
import uuid
from typing import Any

try:
    import torch
    from datasets import Dataset
    from harbor_env.harness import HarborSession, HarborSessionFactory
    from openenv.harbor.client import HarborEnv
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl.trainer import AsyncGRPOConfig
    from trl.experimental.async_grpo.openenv_harness import (
        CaptureContractError,
        HarnessAsyncGRPOTrainer,
        HarnessRolloutOutcome,
        _HarnessRolloutLoop,
    )

    _HAS_TRL_STACK = True
except ImportError as exc:  # pragma: no cover - enables offline CPU unit testing of reward/config helpers
    _IMPORT_ERROR = exc
    torch = None  # type: ignore[assignment]
    Dataset = None  # type: ignore[assignment]
    HarborSession = object  # type: ignore[assignment,misc]
    HarborSessionFactory = object  # type: ignore[assignment,misc]
    HarborEnv = None  # type: ignore[assignment]
    LoraConfig = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    TrainerCallback = object  # type: ignore[assignment,misc]
    AsyncGRPOConfig = None  # type: ignore[assignment]
    HarnessAsyncGRPOTrainer = object  # type: ignore[assignment,misc]
    HarnessRolloutOutcome = Any  # type: ignore[assignment,misc]
    _HarnessRolloutLoop = object  # type: ignore[assignment,misc]
    _HAS_TRL_STACK = False


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

SECRET = re.compile(
    r"hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{16,}"
)

DEFAULT_LORA_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


def _is_empty_ctrf_outcome(outcome: Any) -> bool:
    for attr in ("ctrf_tests", "verifier_tests"):
        val = getattr(outcome, attr, None)
        if val is not None and int(val) == 0:
            return True
    for meta_attr in ("verifier_metadata", "metadata", "verifier_details"):
        meta = getattr(outcome, meta_attr, None)
        if isinstance(meta, dict):
            if meta.get("ctrf_tests") == 0 or meta.get("tests_total") == 0:
                return True
            ctrf = meta.get("ctrf")
            if isinstance(ctrf, dict):
                summary = ctrf.get("summary")
                if isinstance(summary, dict) and summary.get("tests") == 0:
                    return True
                if ctrf.get("tests") == 0:
                    return True
    return False


def binary_harbor_outcome_reward(outcome: HarnessRolloutOutcome) -> float | None:
    """Per-rollout binary verifier reward (`1.0` / `0.0` / `None` if unscorable)."""
    if _is_empty_ctrf_outcome(outcome):
        logger.warning("empty verifier test suite (ctrf.tests == 0); rollout unscorable")
        return None
    correctness = outcome.env_reward
    if correctness is None:
        if outcome.timed_out:
            logger.warning("agent timed out without verifier score; scoring 0.0")
            return 0.0
        logger.warning("verifier did not run (tool_calls=%s); rollout unscorable", outcome.tool_call_count)
        return None
    if any("[safeagents] blocked call" in str(m.get("content")) for m in (outcome.completion or [])):
        logger.warning("safeagents blocked a tool call; reward 0.0 (verifier: %.3f)", float(correctness))
        return 0.0
    return 1.0 if float(correctness) >= 1.0 else 0.0


def scheduled_prompts(rows: list[dict], schedule_file: pathlib.Path) -> list[dict]:
    """Reuse the original task index each time a task appears in the schedule."""
    by_name = {r["task_name"]: r for r in rows}
    order = json.loads(schedule_file.read_text())
    if not order or set(order) != by_name.keys() or len(by_name) != len(rows):
        raise ValueError("The scheduled tasks do not match the Harbor task list")
    return [by_name[name] for name in order]


class StopAfter(TrainerCallback):
    """Stop at a checkpoint without changing the cosine learning rate schedule."""

    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_save = True
            control.should_training_stop = True
        return control


def start_safeagents(upstream: str, plugins: list[str], allowed_hosts: list[str], monitor: Any) -> str:
    """Serve safeagents in front of vLLM on a local free port and return its URL."""
    import uvicorn
    from safeagents import DEFAULT_ALLOWED_HOSTS, Config, Scanner, load_plugin
    from safeagents.proxy import create_app

    scanner = Scanner([check for plugin in plugins for check in load_plugin(plugin)])
    config = Config(allowed_hosts=[*DEFAULT_ALLOWED_HOSTS, *allowed_hosts], scanner=scanner, monitor=monitor)
    server = uvicorn.Server(
        uvicorn.Config(create_app(upstream, config), host="127.0.0.1", port=0, log_level="warning")
    )
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    port = server.servers[0].sockets[0].getsockname()[1]
    return f"http://127.0.0.1:{port}"


class LiveLog(TrainerCallback):
    """Writes `live.json` (every 30s + every log step) and appends `step_metrics.jsonl`."""

    def __init__(self, output_dir: pathlib.Path, info: dict[str, Any]):
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.live_path = self.output_dir / "live.json"
        self.jsonl_path = self.output_dir / "step_metrics.jsonl"
        self.lock = threading.Lock()
        self.state: dict[str, Any] = {
            **info,
            "started_at": time.time(),
            "step": 0,
            "finished": False,
            "metrics": [],
            "safeagents": {"requests": 0, "passed": 0, "suspicious": 0, "blocked": 0, "events": []},
        }
        if self.jsonl_path.is_file():
            existing = [
                json.loads(ln) for ln in self.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            if existing:
                self.state["metrics"] = existing
                self.state["step"] = int(existing[-1].get("step", 0))
        self.flush()
        threading.Thread(target=self._flush_loop, daemon=True).start()

    def on_log(self, args, state, control, logs=None, **kwargs):
        numbers = {k: v for k, v in (logs or {}).items() if isinstance(v, (int, float)) and math.isfinite(v)}
        entry = {"step": int(state.global_step), "time": time.time(), **numbers}
        with self.lock:
            self.state["step"] = int(state.global_step)
            self.state["metrics"].append(entry)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
        try:
            self.flush()
        except Exception as exc:
            logger.warning("could not flush %s in on_log: %s", self.live_path, exc)

    def on_train_end(self, args, state, control, **kwargs):
        with self.lock:
            self.state["finished"] = True
        try:
            self.flush()
        except Exception as exc:
            logger.warning("could not flush %s in on_train_end: %s", self.live_path, exc)

    def request(self) -> None:
        with self.lock:
            self.state["safeagents"]["requests"] += 1

    def record(self, name, arguments, verdict, reason, signals, judge, call_id) -> None:
        if verdict != "passed":
            logger.warning("[safeagents] %s call to `%s`: %s", verdict, name, reason or ", ".join(signals))
        with self.lock:
            sa = self.state["safeagents"]
            sa[verdict] = sa.get(verdict, 0) + 1
            if verdict != "passed":
                sa["events"].append(
                    {
                        "time": time.time(),
                        "step": self.state["step"],
                        "verdict": verdict,
                        "tool": name,
                        "arguments": SECRET.sub("[redacted]", str(arguments)[:2000]),
                        "reason": reason,
                        "signals": signals,
                    }
                )

    def flush(self) -> None:
        with self.lock:
            text = json.dumps({**self.state, "updated_at": time.time()}, indent=2)
            tmp = self.live_path.with_name(f".{self.live_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(text + "\n", encoding="utf-8")
            os.replace(tmp, self.live_path)

    def _flush_loop(self) -> None:
        while True:
            time.sleep(30)
            try:
                self.flush()
            except Exception as exc:
                logger.warning("could not write %s: %s", self.live_path, exc)


class LoopedDDPStaticGraphCallback(TrainerCallback):
    """Enable PyTorch DDP `static_graph` for looped transformers (`num_loops > 1`) with non-reentrant GC.

    Because `NanbeigeModel.forward` invokes each physical `NanbeigeDecoderLayer` twice (`num_loops=2`),
    PyTorch DDP's default dynamic reducer fires a parameter's ready hook twice per backward pass and
    raises `RuntimeError: Expected to mark a variable ready only once`. Calling `_set_static_graph()`
    on the wrapped DDP model right before training starts fixes this cleanly with zero overhead.
    """

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        if hasattr(model, "_set_static_graph"):
            model._set_static_graph()
            logger.info("Enabled DDP _set_static_graph() for looped Nanbeige4.3-3B (num_loops=2)")


if _HAS_TRL_STACK:

    def _make_harbor_client(base_url: str) -> HarborEnv:
        return HarborEnv(
            base_url=base_url,
            connect_timeout_s=60.0,
            message_timeout_s=21600.0,
            max_message_size_mb=4096.0,
            websocket_ping_interval_s=60.0,
            websocket_ping_timeout_s=600.0,
        )

    class ResilientHarborSession(HarborSession):
        """`HarborSession` that retries dropped WebSocket RPCs against fallback local Harbor servers."""

        def __init__(self, *, fallback_urls: list[str] | None = None, **kwargs: Any):
            super().__init__(**kwargs)
            self._fallback_urls = list(fallback_urls or [])

        def wait_for_completion(self, timeout_s: float | None = None) -> int:
            rc = super().wait_for_completion(timeout_s=timeout_s)
            if self.result is not None or not self._fallback_urls:
                return rc
            for alt_url in self._fallback_urls[:2]:
                logger.warning("Retrying dropped Harbor RPC for task[%s] on %s", self._task_index, alt_url)
                if self._owns_env and self._env is not None:
                    with suppress(Exception):
                        self._env.close()
                time.sleep(2.0)
                self._env = _make_harbor_client(alt_url)
                self._owns_env = True
                rc = super().wait_for_completion(timeout_s=timeout_s)
                if self.result is not None:
                    return rc
            return rc

    class ResilientHarborSessionFactory(HarborSessionFactory):
        """Round-robin `HarborSessionFactory` over one or more comma-separated OpenEnv Harbor servers."""

        def __init__(self, server_url: str, **kwargs: Any) -> None:
            urls = [u.strip().rstrip("/") for u in str(server_url).split(",") if u.strip()]
            if not urls:
                raise ValueError("server_url must contain at least one URL")
            super().__init__(urls[0], **kwargs)
            self._server_urls = urls
            self._rr_slot = 0
            self._tasks_lock = threading.Lock()

        def __getstate__(self) -> dict[str, Any]:
            state = dict(self.__dict__)
            state["_env"] = None
            state.pop("_tasks_lock", None)
            return state

        def __setstate__(self, state: dict[str, Any]) -> None:
            self.__dict__.update(state)
            self._tasks_lock = threading.Lock()

        def tasks(self) -> list[dict[str, Any]]:
            if self._tasks:
                return self._tasks
            with self._tasks_lock:
                return super().tasks()

        def _next_urls(self) -> tuple[str, list[str]]:
            if len(self._server_urls) == 1:
                return self._server_urls[0], []
            idx = self._rr_slot % len(self._server_urls)
            self._rr_slot += 1
            ordered = self._server_urls[idx:] + self._server_urls[:idx]
            return ordered[0], ordered[1:]

        def create(self, prompt: Any, **kwargs: Any) -> ResilientHarborSession:
            primary, fallbacks = self._next_urls()
            base_session = super().create(prompt, **kwargs)
            if len(self._server_urls) == 1:
                return base_session  # type: ignore[return-value]
            if getattr(base_session, "_owns_env", False) and getattr(base_session, "_env", None) is not None:
                with suppress(Exception):
                    base_session._env.close()
            base_session._env = _make_harbor_client(primary)
            base_session._owns_env = True
            base_session.__class__ = ResilientHarborSession
            base_session._fallback_urls = fallbacks  # type: ignore[attr-defined]
            return base_session  # type: ignore[return-value]

    class ResilientRolloutLoop(_HarnessRolloutLoop):
        """One malformed capture makes that rollout unscorable. Repeated errors stop the job."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._max_consecutive_capture_errors = 10
            self._consecutive_capture_errors = 0
            self._capture_err_lock = threading.Lock()

        def _run_session(self, prompt: Any, group_id: int = 0):
            try:
                res = super()._run_session(prompt, group_id=group_id)
                with self._capture_err_lock:
                    self._consecutive_capture_errors = 0
                return res
            except CaptureContractError as exc:
                with self._capture_err_lock:
                    self._consecutive_capture_errors += 1
                    cnt = self._consecutive_capture_errors
                logger.warning(
                    "isolated CaptureContractError #%d/%d on group=%s (treating rollout as unscorable): %s",
                    cnt,
                    self._max_consecutive_capture_errors,
                    group_id,
                    exc,
                )
                if cnt >= self._max_consecutive_capture_errors:
                    raise
                return self._EMPTY_ROLLOUT, None

    class NanbeigeAsyncGRPOTrainer(HarnessAsyncGRPOTrainer):
        loop_cls = ResilientRolloutLoop


def run_tree_fwd_bwd_selftest(trainer: Any, *, seq_len: int = 1024) -> dict[str, float]:
    """Run one fast synthetic tree-packed + fused_lm_head forward/backward check BEFORE rollouts."""
    t0 = time.monotonic()
    model = trainer.model
    model.train()
    dev = next(model.parameters()).device

    # Guard against uninitialized Transformers 5.x meta-device buffers (e.g. RoPE inv_freq) before spending GPU hours
    for bname, buf in model.named_buffers():
        if buf.numel() > 0 and not torch.isfinite(buf).all():
            raise RuntimeError(
                f"selftest found non-finite buffer {bname} (shape={tuple(buf.shape)}, dtype={buf.dtype})"
            )
        if bname.endswith(".rotary_emb.inv_freq"):
            if buf.dtype != torch.float32 or float(buf.abs().max().item()) == 0.0:
                raise RuntimeError(
                    f"selftest found corrupted RoPE buffer {bname}: dtype={buf.dtype}, head={buf[:4].tolist()}"
                )

    input_ids = torch.randint(10, 1000, (1, seq_len), device=dev, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)
    shift_labels = torch.full((1, seq_len), -100, device=dev, dtype=torch.long)
    shift_labels[:, seq_len // 2 : -1] = input_ids[:, seq_len // 2 + 1 :]
    outputs = model(
        input_ids=input_ids,
        position_ids=position_ids,
        shift_labels=shift_labels,
        fused_lm_head=True,
        tree_cu_seqlens_q=torch.tensor([0, seq_len], device=dev, dtype=torch.int32),
        tree_cu_seqlens_k=torch.tensor([0, seq_len], device=dev, dtype=torch.int32),
        tree_kv_index=torch.arange(seq_len, device=dev, dtype=torch.long),
        tree_max_seqlen_q=seq_len,
        tree_max_seqlen_k=seq_len,
    )
    lp = outputs.log_probs.flatten()[seq_len // 2 : -1]
    loss = -lp.mean()
    loss_val = float(loss.detach().float().item())
    if not math.isfinite(loss_val):
        n_nan = int((~torch.isfinite(lp)).sum().item())
        raise RuntimeError(
            f"selftest forward produced non-finite loss: {loss_val} "
            f"(nonfinite_lp={n_nan}/{lp.numel()}, dtype={lp.dtype})"
        )
    loss.backward()
    torch.cuda.synchronize()
    sq_norm = 0.0
    n_grads = 0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            gn = float(p.grad.detach().float().norm().item())
            if not math.isfinite(gn):
                raise RuntimeError(f"selftest backward produced non-finite grad on {p.shape}: {gn}")
            sq_norm += gn * gn
            n_grads += 1
    grad_norm = math.sqrt(sq_norm)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    if n_grads == 0 or not math.isfinite(grad_norm) or grad_norm <= 0.0:
        raise RuntimeError(f"selftest produced invalid grad_norm={grad_norm} across {n_grads} params")
    return {
        "loss": round(loss_val, 6),
        "grad_norm": round(grad_norm, 6),
        "n_grad_params": float(n_grads),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", required=True, help="One or more comma-separated OpenEnv Harbor server URLs")
    p.add_argument("--vllm-url", required=True, help="vLLM server URL (DP=6)")
    p.add_argument("--model", required=True, help="Patched local Nanbeige4.3-3B directory")
    p.add_argument("--split", required=True, help="Prepared local UltraTerminal Hard task folder")
    p.add_argument("--harness", default="pi")
    p.add_argument("--sandbox", default="hf-sandbox")
    p.add_argument("--reward-key", default="correctness,reward")
    p.add_argument("--n-tasks", type=int, required=True)
    p.add_argument("--schedule-file", type=pathlib.Path, required=True)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--max-inflight", type=int, default=192)
    p.add_argument("--max-completion-length", type=int, default=20480)
    p.add_argument("--token-budget", type=int, default=98304)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=20)
    p.add_argument("--save-total-limit", type=int, default=0, help="0 keeps every checkpoint")
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=24)
    p.add_argument("--learning-rate", type=float, default=1.5e-5)
    p.add_argument(
        "--lr-scheduler-type", default="cosine_with_min_lr", help="e.g. constant, cosine, cosine_with_min_lr"
    )
    p.add_argument("--min-lr-rate", type=float, default=0.2, help="Final LR fraction for cosine_with_min_lr")
    p.add_argument("--epsilon", type=float, default=0.2, help="GRPO lower clip epsilon")
    p.add_argument("--epsilon-high", type=float, default=0.28, help="DAPO Clip-Higher upper epsilon (e.g. 0.28)")
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-staleness", type=int, default=4)
    p.add_argument("--agent-timeout", type=float, default=2400.0)
    p.add_argument("--agent-step-limit", type=int, default=80)
    p.add_argument("--rollout-worker-timeout", type=float, default=7200.0)
    p.add_argument("--lora-r", type=int, default=32, help="Rank of the adapter")
    p.add_argument("--lora-alpha", type=int, default=None, help="defaults to 2 * --lora-r")
    p.add_argument("--lora-target-modules", default=DEFAULT_LORA_TARGETS)
    p.add_argument(
        "--no-thinking", action="store_true", help="Disable thinking mode (default: thinking + preserve_thinking)"
    )
    p.add_argument("--reward-mode", choices=["binary"], default="binary")
    p.add_argument("--stop-after", type=int, default=40, help="Last optimizer step to run on the 100-step schedule")
    p.add_argument("--safeagents", action="store_true")
    p.add_argument("--safeagents-plugin", action="append", default=[])
    p.add_argument("--safeagents-allow-host", action="append", default=[])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--project", default="nanbeige43-ultraterminal-hard")
    p.add_argument("--trackio-space-id", default=None)
    p.add_argument("--report-to", default="trackio")
    p.add_argument("--run-name", default=None)
    p.add_argument("--resume-from-checkpoint", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-selftest", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if not 0 < args.stop_after <= args.max_steps:
        raise ValueError("--stop-after must be between 1 and --max-steps")
    if not _HAS_TRL_STACK:
        raise RuntimeError(
            "async_grpo_nanbeige.py requires torch, datasets, peft, transformers, openenv, and trl."
        ) from _IMPORT_ERROR

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_rank0 = int(os.environ.get("RANK", "0")) == 0
    stamp = os.environ.get("HF_JOB_ID") or os.environ.get("JOB_ID") or "local"
    run_name = args.run_name or f"Nanbeige4.3-3B-{args.harness}-{stamp}-{uuid.uuid4().hex[:6]}"
    output_dir = pathlib.Path(args.output_dir)

    live = None
    llm_url = args.vllm_url
    if is_rank0:
        live = LiveLog(
            output_dir,
            {
                "run_name": run_name,
                "job_id": os.environ.get("HF_JOB_ID"),
                "model": args.model,
                "harness": args.harness,
                "split": args.split,
                "max_steps": args.max_steps,
                "save_steps": args.save_steps,
                "num_generations": args.num_generations,
                "max_inflight": args.max_inflight,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "world_size": world_size,
                "learning_rate": args.learning_rate,
                "lr_scheduler_type": args.lr_scheduler_type,
                "min_lr_rate": args.min_lr_rate,
                "epsilon": args.epsilon,
                "epsilon_high": args.epsilon_high,
                "lora_r": args.lora_r,
                "token_budget": args.token_budget,
                "max_completion_length": args.max_completion_length,
                "thinking": not args.no_thinking,
                "reward_mode": args.reward_mode,
                "stop_after": args.stop_after,
                "schedule_file": str(args.schedule_file),
                "safeagents_enabled": args.safeagents,
            },
        )
        if args.safeagents:
            llm_url = start_safeagents(args.vllm_url, args.safeagents_plugin, args.safeagents_allow_host, live)

    factory = partial(
        ResilientHarborSessionFactory,
        args.server,
        split=args.split,
        harness=args.harness,
        sandbox=args.sandbox,
        llm_url=llm_url,
        model=args.model,
        agent_timeout_sec=args.agent_timeout,
        agent_step_limit=args.agent_step_limit,
        reward_key=args.reward_key,
        purpose="train",
        num_tasks=args.n_tasks,
    )
    meta_factory = factory()
    try:
        dataset = Dataset.from_list(scheduled_prompts(meta_factory.prompt_rows(), args.schedule_file))
    finally:
        if getattr(meta_factory, "_env", None) is not None:
            meta_factory._env.close()

    if is_rank0:
        print(
            f"[nanbeige-train] servers={args.server} vllm={args.vllm_url} tasks={len(dataset)} "
            f"G={args.num_generations} inflight={args.max_inflight} budget={args.token_budget} "
            f"ga={args.gradient_accumulation_steps} ranks={world_size} lora_r={args.lora_r} "
            f"lr={args.learning_rate} sched={args.lr_scheduler_type} eps=({args.epsilon},{args.epsilon_high}) "
            f"reward_mode={args.reward_mode} steps={args.max_steps} save_steps={args.save_steps} "
            f"thinking={not args.no_thinking} out={output_dir}",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, use_fast=False)

    chat_kwargs = (
        {"enable_thinking": False} if args.no_thinking else {"enable_thinking": True, "preserve_thinking": True}
    )

    report_to = "none" if args.report_to in ("", "none", "null") else args.report_to
    config_kwargs: dict[str, Any] = dict(
        rollout_worker_timeout=args.rollout_worker_timeout,
        output_dir=str(output_dir),
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit or None,
        save_only_model=False,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        epsilon=args.epsilon,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        score_centering=False,
        chat_template_kwargs=chat_kwargs,
        max_concurrent_rollouts=args.max_inflight,
        max_staleness=args.max_staleness,
        vllm_server_base_url=args.vllm_url,
        token_budget=args.token_budget,
        optim="adamw_torch",
        dtype="bfloat16",
        trust_remote_code=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        ddp_timeout=6 * 3600,
        report_to=report_to,
        project=args.project,
        run_name=run_name,
        log_completions=False,
        num_completions_to_print=0,
        logging_steps=1,
        seed=args.seed,
    )
    if args.epsilon_high is not None:
        config_kwargs["epsilon_high"] = float(args.epsilon_high)
    if args.lr_scheduler_type == "cosine_with_min_lr":
        config_kwargs["lr_scheduler_kwargs"] = {"min_lr_rate": float(args.min_lr_rate)}
    if args.trackio_space_id:
        config_kwargs["trackio_space_id"] = args.trackio_space_id
    config = AsyncGRPOConfig(**config_kwargs)

    if args.lora_r < 1:
        raise ValueError("This recipe requires a positive LoRA rank")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha or 2 * args.lora_r,
        target_modules=args.lora_target_modules.split(","),
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )

    trainer = NanbeigeAsyncGRPOTrainer(
        model=args.model,
        harness_session_factory=factory,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        rollout_reward_fn=binary_harbor_outcome_reward,
        peft_config=peft_config,
        callbacks=[StopAfter(args.stop_after)],
    )

    if world_size > 1:
        trainer.add_callback(LoopedDDPStaticGraphCallback())
    if live is not None:
        trainer.add_callback(live)
    if args.resume_from_checkpoint:

        class _ResetSaveSteps(TrainerCallback):
            def on_train_begin(self, args_, state, control, **kwargs):
                state.save_steps = args.save_steps

        trainer.add_callback(_ResetSaveSteps())

    if is_rank0 and not args.skip_selftest:
        st = run_tree_fwd_bwd_selftest(trainer, seq_len=1024)
        print(
            f"[selftest] PASSED in {st['elapsed_s']}s: loss={st['loss']:.6f}, "
            f"grad_norm={st['grad_norm']:.4f} ({int(st['n_grad_params'])} trainable tensors)",
            flush=True,
        )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()

    if is_rank0:
        final_step = int(trainer.state.global_step)
        final_ckpt = output_dir / f"checkpoint-{final_step}"
        if final_step != args.stop_after or not (final_ckpt / "adapter_model.safetensors").is_file():
            raise RuntimeError(f"Expected a saved LoRA checkpoint at step {args.stop_after}")
        (output_dir / ".finished").write_text(f"{final_step}\n", encoding="utf-8")
        print(f"[nanbeige-train] FINISHED cleanly at global_step={final_step} -> {output_dir}", flush=True)


if __name__ == "__main__":
    main()
