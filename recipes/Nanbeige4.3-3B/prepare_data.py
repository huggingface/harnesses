"""Stage the ordered UltraTerminal training list for Harbor on HF Sandboxes.

Download each task once. The trainer reads the repeated task names in schedule.json.
The launcher's HF Sandbox proxy needs internet access. Normalize task resources, omit
the Hub token and adapt each source's Docker build steps to its prebuilt image.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import re
import shlex
import shutil
import tarfile
import tomllib
from tempfile import TemporaryDirectory
from typing import Any

ULTRATERMINAL_REPO = "harness-hub/UltraTerminal"
ULTRATERMINAL_REVISION = "bcf9795872190c41f407e20f54dbb053e0b2c298"


def _tar_gz_b64_dir(src_dir: pathlib.Path, *, exclude_names: set[str] | None = None) -> str:
    buf = io.BytesIO()
    excluded = exclude_names or set()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.GNU_FORMAT) as tar:
        for path in sorted(src_dir.rglob("*")):
            rel = path.relative_to(src_dir)
            if rel.parts and rel.parts[0] in excluded:
                continue
            info = tar.gettarinfo(str(path), arcname=rel.as_posix())
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            info.mtime = 1767225600
            if path.is_file():
                with path.open("rb") as fh:
                    tar.addfile(info, fh)
            elif path.is_dir():
                tar.addfile(info)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _tar_gz_b64_single(name: str, data: bytes) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.GNU_FORMAT) as tar:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        info.mode = 0o755
        info.uid = 0
        info.gid = 0
        info.mtime = 1767225600
        tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_dockerfile_instructions(dockerfile_text: str) -> list[tuple[str, str]]:
    logical_lines: list[str] = []
    cur = ""
    for raw in dockerfile_text.splitlines():
        stripped = raw.strip()
        if not cur and (not stripped or stripped.startswith("#")):
            continue
        if cur and stripped.startswith("#"):
            continue
        if raw.rstrip().endswith("\\"):
            cur += raw.rstrip()[:-1] + " "
        else:
            cur += raw
            if cur.strip():
                logical_lines.append(cur.strip())
            cur = ""
    if cur.strip():
        logical_lines.append(cur.strip())

    out: list[tuple[str, str]] = []
    for line in logical_lines:
        parts = line.split(None, 1)
        if len(parts) == 2:
            out.append((parts[0].upper(), parts[1].strip()))
        elif len(parts) == 1:
            out.append((parts[0].upper(), ""))
    return out


def _toml_quote(s: str) -> str:
    return json.dumps(s)


def _strip_toml_section(text: str, section_header: str) -> str:
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    skipping = False
    target = f"[{section_header}]"
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if s == target:
                skipping = True
                continue
            skipping = False
        if not skipping:
            out.append(line)
    return "".join(out)


def _ensure_env_key(text: str, key: str, value_toml: str) -> str:
    lines = text.splitlines(keepends=True)
    in_env = False
    env_header_idx = -1
    key_pat = re.compile(rf"^{re.escape(key)}\s*=")
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            in_env = s == "[environment]"
            if in_env:
                env_header_idx = i
            continue
        if in_env and key_pat.match(s):
            lines[i] = f"{key} = {value_toml}\n"
            return "".join(lines)
    if env_header_idx >= 0:
        lines.insert(env_header_idx + 1, f"{key} = {value_toml}\n")
        return "".join(lines)
    return text.rstrip("\n") + f"\n\n[environment]\n{key} = {value_toml}\n"


def _append_section(text: str, header: str, body_lines: list[str]) -> str:
    text = _strip_toml_section(text, header)
    block = f"\n[{header}]\n" + "\n".join(body_lines) + "\n"
    return text.rstrip("\n") + "\n" + block


def _set_healthcheck(text: str, command: str, timeout_sec: float = 600.0) -> str:
    return _append_section(
        text,
        "environment.healthcheck",
        [
            f"command = {_toml_quote(command)}",
            f"timeout_sec = {timeout_sec}",
            "retries = 0",
            "interval_sec = 5.0",
        ],
    )


def _extract_env_vars(instrs: list[tuple[str, str]]) -> dict[str, str]:
    env_vars: dict[str, str] = {}
    for op, arg in instrs:
        if op != "ENV":
            continue
        for m in re.finditer(r'([A-Za-z_][A-Za-z0-9_]*)=("[^"]*"|\'[^\']*\'|\S+)', arg):
            env_vars[m.group(1)] = m.group(2).strip('"').strip("'")
    return env_vars


def _build_dockerfile_setup_script(
    instrs: list[tuple[str, str]],
    *,
    staged_files_dir: str | None = None,
    skip_copy_workspace: bool = False,
) -> tuple[str, str | None, dict[str, str]]:
    cmds: list[str] = ["set -e"]
    workdir: str | None = None
    env_vars = _extract_env_vars(instrs)
    for k, v in env_vars.items():
        cmds.append(f"export {k}={shlex.quote(v)}")

    entrypoint_cmd: str | None = None
    for op, arg in instrs:
        if op == "WORKDIR":
            workdir = arg.strip().strip('"').strip("'")
            cmds.append(f"mkdir -p {shlex.quote(workdir)} && cd {shlex.quote(workdir)}")
        elif op == "COPY":
            if arg.startswith("--from="):
                continue
            parts = shlex.split(arg)
            if len(parts) < 2:
                continue
            src, dst = parts[0], parts[-1]
            if skip_copy_workspace and src.rstrip("/") == "workspace" and dst.rstrip("/") == "/workspace":
                continue
            if staged_files_dir is None:
                continue
            src_clean = src.lstrip("./")
            src_full = f"{staged_files_dir}/{src_clean}"
            if dst.endswith("/"):
                cmds.append(
                    f"mkdir -p {shlex.quote(dst)} && cp -a {shlex.quote(src_full)}/. {shlex.quote(dst)} 2>/dev/null "
                    f"|| cp -a {shlex.quote(src_full)} {shlex.quote(dst)}"
                )
            else:
                parent = str(pathlib.Path(dst).parent)
                cmds.append(f"mkdir -p {shlex.quote(parent)} && cp -a {shlex.quote(src_full)} {shlex.quote(dst)}")
        elif op == "RUN":
            run_cmd = arg.strip()
            if "astral.sh/uv" in run_cmd:
                cmds.append(f"command -v uv >/dev/null 2>&1 || ({run_cmd}) || true")
            elif run_cmd.startswith("apt-get update"):
                cmds.append(f"DEBIAN_FRONTEND=noninteractive bash -c {shlex.quote(run_cmd)} || true")
            else:
                cmds.append(run_cmd)
        elif op == "ENTRYPOINT":
            try:
                ep = json.loads(arg)
                if isinstance(ep, list) and ep:
                    entrypoint_cmd = str(ep[0])
            except ValueError:
                entrypoint_cmd = arg.strip()

    if entrypoint_cmd:
        cmds.append(
            f"if [ -x {shlex.quote(entrypoint_cmd)} ]; then "
            f"nohup {shlex.quote(entrypoint_cmd)} true >/dev/null 2>&1 & sleep 1; fi"
        )

    return "\n".join(cmds) + "\n", workdir, env_vars


def _normalize_common_toml(text: str, *, sandbox_memory_mb: int = 4096) -> str:
    text = text.replace('"${OPENAI_API_KEY}"', '"${OPENAI_API_KEY:-}"')
    text = text.replace('HF_TOKEN = "${HF_TOKEN}"', 'HF_TOKEN = ""')
    text = re.sub(r'^memory\s*=\s*"[^"]*"\s*\n?', "", text, flags=re.M)
    if re.search(r"^memory_mb\s*=", text, flags=re.M):

        def _raise_mem(m: re.Match[str]) -> str:
            cur = int(m.group(1))
            return f"memory_mb = {max(cur, int(sandbox_memory_mb))}"

        text = re.sub(r"^memory_mb\s*=\s*(\d+).*$", _raise_mem, text, flags=re.M)
    else:
        text = _ensure_env_key(text, "memory_mb", str(int(sandbox_memory_mb)))

    text = re.sub(r"^allow_internet\s*=\s*false$", "allow_internet = true", text, flags=re.M)
    text = re.sub(r'^network_mode\s*=\s*"no-network"$', 'network_mode = "public"', text, flags=re.M)
    text = re.sub(r'^network_mode\s*=\s*"allowlist"$', 'network_mode = "public"', text, flags=re.M)
    text = re.sub(r"^allowed_hosts\s*=.*\n?", "", text, flags=re.M)
    text = re.sub(r"^network_allow\s*=.*\n?", "", text, flags=re.M)
    return text


def stage_hard_task_for_hf_sandbox(
    task_dir: pathlib.Path,
    *,
    pool: str = "",
    sandbox_memory_mb: int = 4096,
) -> dict[str, Any]:
    """Prepare one `UltraTerminal` `hard` Harbor bundle for `HFSandboxEnvironment`."""
    toml_path = task_dir / "task.toml"
    text = toml_path.read_text(encoding="utf-8")
    parsed = tomllib.loads(text)
    meta = parsed.get("metadata") or {}
    env_cfg = parsed.get("environment") or {}
    env_dir = task_dir / "environment"
    dockerfile = env_dir / "Dockerfile"
    effective_pool = pool or str(meta.get("source_pool") or "")
    route = "passthrough"

    # MiMo Code — switch to shared-container grading with git diff guard
    if effective_pool == "mimo_code" or str(meta.get("adapter", "")).startswith("ws2_mimo_code"):
        text = re.sub(r'^environment_mode\s*=\s*"separate"$', 'environment_mode = "shared"', text, flags=re.M)
        text = re.sub(r"^artifact_paths\s*=.*\n?", "", text, flags=re.M)
        test_sh = task_dir / "tests" / "test.sh"
        if test_sh.is_file():
            tsh = test_sh.read_text(encoding="utf-8")
            old_line = 'if [ "$DIFF_BYTES" -gt 0 ]; then'
            new_line = 'if [ "$DIFF_BYTES" -gt 0 ] && [ -z "$(git status --porcelain)" ]; then'
            if old_line in tsh and new_line not in tsh:
                test_sh.write_text(tsh.replace(old_line, new_line, 1), encoding="utf-8")
        route = "mimo_code_shared"

    # MiMo Terminal — already carries [environment.healthcheck]
    elif effective_pool == "mimo_terminal" or (
        isinstance(env_cfg.get("healthcheck"), dict)
        and "/var/lib/mimo/ready" in str(env_cfg["healthcheck"].get("command", ""))
    ):
        route = "mimo_terminal_ready"

    # Frontier Synth with environment/workspace/ — promote workspace & drop Dockerfile
    elif (env_dir / "workspace").is_dir():
        ws_dir = env_dir / "workspace"
        instrs = _parse_dockerfile_instructions(dockerfile.read_text(encoding="utf-8")) if dockerfile.is_file() else []
        setup_script, df_workdir, env_vars = _build_dockerfile_setup_script(instrs, skip_copy_workspace=True)
        workdir = df_workdir or "/workspace"

        tmp_ws = task_dir / ".ws_stage_tmp"
        if tmp_ws.exists():
            shutil.rmtree(tmp_ws)
        shutil.move(str(ws_dir), str(tmp_ws))
        if dockerfile.is_file():
            dockerfile.unlink()
        for item in list(tmp_ws.iterdir()):
            dst = env_dir / item.name
            if dst.exists():
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            shutil.move(str(item), str(dst))
        tmp_ws.rmdir()

        text = _ensure_env_key(text, "workdir", _toml_quote(workdir))
        if env_vars:
            env_lines = [f"{k} = {_toml_quote(v)}" for k, v in sorted(env_vars.items())]
            text = _append_section(text, "environment.env", env_lines)
        test_sh = task_dir / "tests" / "test.sh"
        # HF Sandbox connects to the model over the network. The offline egress test does not apply here.
        test_py = task_dir / "tests" / "test_outputs.py"
        if (
            test_sh.is_file()
            and test_py.is_file()
            and "def test_egress_blocked" in test_py.read_text(encoding="utf-8", errors="replace")
        ):
            tsh = test_sh.read_text(encoding="utf-8")
            if "not test_egress_blocked" not in tsh:
                tsh = tsh.replace(
                    "-m pytest /tests/test_outputs.py",
                    '-m pytest /tests/test_outputs.py -k "not test_egress_blocked"',
                    1,
                )
                tsh = re.sub(
                    r"tests >= (\d+)",
                    lambda m: f"tests >= {max(1, int(m.group(1)) - 1)}",
                    tsh,
                    count=1,
                )
                test_sh.write_text(tsh, encoding="utf-8")
        has_vendored_pytest = (task_dir / "tests" / "_vendor" / "pytest.py").is_file()
        needs_pytest = (
            not has_vendored_pytest
            and test_sh.is_file()
            and "pytest" in test_sh.read_text(encoding="utf-8", errors="replace")
            and "pytest" not in setup_script
        )
        if needs_pytest:
            setup_script = (
                "set -e\n"
                "python3 -c 'import pytest' 2>/dev/null "
                "|| pip install --no-cache-dir --break-system-packages -q pytest==8.3.5 2>/dev/null "
                "|| pip install --no-cache-dir -q pytest==8.3.5 2>/dev/null "
                "|| (apt-get -o Acquire::ForceIPv4=true update -qq && "
                "DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::ForceIPv4=true install -y -qq python3-pytest >/dev/null)\n"
                + setup_script
            )
        if needs_pytest or any(op == "RUN" for op, _ in instrs):
            b64 = _tar_gz_b64_single("setup.sh", setup_script.encode("utf-8"))
            hc = (
                "bash -c 'test -f /var/lib/tb4_ready || { mkdir -p /var/lib/tb4 && "
                f"echo {b64} | base64 -d | tar --no-same-owner -xzf - -C /var/lib/tb4 && "
                "bash /var/lib/tb4/setup.sh && touch /var/lib/tb4_ready; }'"
            )
            text = _set_healthcheck(text, hc, timeout_sec=480.0)
        route = "frontier_workspace_promoted"

    # TermGrade — embed environment/setup.sh into healthcheck
    elif effective_pool == "termgrade" or (
        dockerfile.is_file()
        and (env_dir / "setup.sh").is_file()
        and "ds_setup.sh" in dockerfile.read_text(encoding="utf-8", errors="replace")
    ):
        setup_sh = env_dir / "setup.sh"
        wrapper = (
            "#!/bin/bash\n"
            "set -e\n"
            "mkdir -p /app && cd /app\n"
            "bash /var/lib/tb4/ds_setup.sh 2>/dev/null || true\n"
            "rm -f /tests/*.py /solution/* 2>/dev/null || true\n"
            "rm -rf /tmp/ds_setup.sh /tmp/setup.sh /setup.sh /var/lib/tb4/ds_setup.sh 2>/dev/null || true\n"
            "mkdir -p /solution\n"
        )
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.GNU_FORMAT) as tar:
            for fname, raw in (("ds_setup.sh", setup_sh.read_bytes()), ("run_setup.sh", wrapper.encode("utf-8"))):
                info = tarfile.TarInfo(name=fname)
                info.size = len(raw)
                info.mode = 0o755
                info.mtime = 1767225600
                tar.addfile(info, io.BytesIO(raw))
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        hc = (
            "bash -c 'test -f /var/lib/tb4_ready || { mkdir -p /var/lib/tb4 && "
            f"echo {b64} | base64 -d | tar --no-same-owner -xzf - -C /var/lib/tb4 && "
            "bash /var/lib/tb4/run_setup.sh && touch /var/lib/tb4_ready; }'"
        )
        text = _ensure_env_key(text, "workdir", '"/app"')
        text = _set_healthcheck(text, hc, timeout_sec=300.0)
        route = "termgrade_healthcheck"

    # SmolDataEnvs — embed bundled environment/input/ into healthcheck
    elif effective_pool in ("smoldataenvs", "smoldataenvs_train"):
        text = _ensure_env_key(text, "workdir", '"/workdir"')
        if (env_dir / "input").is_dir() and any((env_dir / "input").iterdir()):
            b64 = _tar_gz_b64_dir(env_dir / "input")
            hc = (
                "bash -c 'mkdir -p /home/user/input && "
                '([ -n "$(ls -A /home/user/input 2>/dev/null)" ] || '
                f"(echo {b64} | base64 -d | tar --no-same-owner -xzf - -C /home/user/input)) && "
                '[ -n "$(ls -A /home/user/input 2>/dev/null)" ]\''
            )
            text = _set_healthcheck(text, hc, timeout_sec=180.0)
            route = "smoldata_bundled_input"
        else:
            route = "smoldata_ready"

    # traj2envs — prebuilt image with fixed workdir
    elif effective_pool == "traj2envs_rl":
        text = _ensure_env_key(text, "workdir", '"/data/agent/choucisan"')
        route = "traj2envs_workdir"

    # SETA — pack non-Dockerfile files + Dockerfile COPY/RUN/ENTRYPOINT into healthcheck
    elif effective_pool == "seta_env":
        instrs = _parse_dockerfile_instructions(dockerfile.read_text(encoding="utf-8")) if dockerfile.is_file() else []
        non_df = [p for p in env_dir.iterdir() if p.name != "Dockerfile"] if env_dir.is_dir() else []
        staged_files_dir = "/tmp/tb4_env_files" if non_df else None
        setup_script, df_workdir, env_vars = _build_dockerfile_setup_script(
            instrs, staged_files_dir=staged_files_dir, skip_copy_workspace=False
        )
        workdir = df_workdir or "/app"
        text = _ensure_env_key(text, "workdir", _toml_quote(workdir))
        if env_vars:
            env_lines = [f"{k} = {_toml_quote(v)}" for k, v in sorted(env_vars.items())]
            text = _append_section(text, "environment.env", env_lines)
        if non_df or any(op in ("RUN", "COPY", "ENTRYPOINT") for op, _ in instrs):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.GNU_FORMAT) as tar:
                if non_df:
                    for path in sorted(env_dir.rglob("*")):
                        rel = path.relative_to(env_dir)
                        if rel.parts and rel.parts[0] == "Dockerfile":
                            continue
                        info = tar.gettarinfo(str(path), arcname=f"files/{rel.as_posix()}")
                        info.uid = 0
                        info.gid = 0
                        info.mtime = 1767225600
                        if path.is_file():
                            with path.open("rb") as fh:
                                tar.addfile(info, fh)
                        elif path.is_dir():
                            tar.addfile(info)
                sbytes = setup_script.encode("utf-8")
                sinfo = tarfile.TarInfo(name="setup.sh")
                sinfo.size = len(sbytes)
                sinfo.mode = 0o755
                sinfo.mtime = 1767225600
                tar.addfile(sinfo, io.BytesIO(sbytes))
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            hc = (
                "bash -c 'test -f /var/lib/tb4_ready || { mkdir -p /tmp/tb4_stage /tmp/tb4_env_files && "
                f"echo {b64} | base64 -d | tar --no-same-owner -xzf - -C /tmp/tb4_stage && "
                "([ ! -d /tmp/tb4_stage/files ] || cp -a /tmp/tb4_stage/files/. /tmp/tb4_env_files/) && "
                "bash /tmp/tb4_stage/setup.sh && rm -rf /tmp/tb4_stage /tmp/tb4_env_files && "
                "touch /var/lib/tb4_ready; }'"
            )
            text = _set_healthcheck(text, hc, timeout_sec=600.0)
        route = "seta_dockerfile_healthcheck"

    # TMax 13K — remove single-service platform-only docker-compose.yaml & ensure /workspace + /app
    elif effective_pool == "tmax_13k":
        for compose_name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml"):
            cf = env_dir / compose_name
            if cf.is_file():
                cf.unlink()
        text = _ensure_env_key(text, "workdir", '"/app"')
        hc = "bash -c 'mkdir -p /workspace /output /logs/verifier /root && ([ -d /app ] || ln -sf /workspace /app)'"
        if not isinstance(env_cfg.get("healthcheck"), dict):
            text = _set_healthcheck(text, hc, timeout_sec=120.0)
        route = "tmax_single_container"

    text = _normalize_common_toml(text, sandbox_memory_mb=sandbox_memory_mb)
    toml_path.write_text(text, encoding="utf-8")
    tomllib.loads(text)
    return {"task_id": task_dir.name, "pool": effective_pool, "route": route}


def training_rows(index: pathlib.Path, task_ids: list[str]) -> dict[str, dict]:
    """Resolve the schedule against the pinned train split. Refuse missing or ineligible tasks."""
    rows = {}
    wanted = set(task_ids)
    for line in index.read_text().splitlines():
        row = json.loads(line)
        tid = row["task_id"]
        if tid not in wanted:
            continue
        source = json.loads(row["source_record_json"])
        if (
            source["split"] != "train"
            or row.get("training_admissible") is False
            or row.get("usage") in ("quarantine_only", "held_out_eval")
            or source.get("tb4_domain") == "Security"
            or not source.get("strict_offline_ready", True)
            or source.get("brittle_verifier_flag")
            or source.get("crashes_fix_binary_flag")
            or source.get("joint_qualification_tier") == "saturated_easy"
            or tid in rows
        ):
            raise ValueError(f"Ineligible or ambiguous training task {tid}")
        rows[tid] = row
    if not rows or rows.keys() != wanted:
        raise ValueError(f"Unresolved task list ({len(rows)} of {len(wanted)} unique tasks)")
    return rows


def prepare(out: pathlib.Path, task_file: pathlib.Path):
    from harbor.models.task.config import TaskConfig
    from huggingface_hub import hf_hub_download, snapshot_download

    ids = task_file.read_text().splitlines()
    pin = dict(repo_type="dataset", revision=ULTRATERMINAL_REVISION)
    index = hf_hub_download(ULTRATERMINAL_REPO, "data/hard.jsonl", **pin)
    rows = training_rows(pathlib.Path(index), ids)
    print(f"Staging {len(rows)} tasks for {len(ids)} prompts", flush=True)
    tasks = out / "tasks"
    tasks.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out.parent) as tmp:
        snapshot_download(
            ULTRATERMINAL_REPO,
            **pin,
            local_dir=tmp,
            max_workers=16,
            allow_patterns=[row["task_path"] + "/**" for row in rows.values()],
        )
        for tid, row in rows.items():
            task = tasks / tid
            shutil.move(str(pathlib.Path(tmp) / row["task_path"]), task)
            stage_hard_task_for_hf_sandbox(task, pool=row["pool"])
            TaskConfig.model_validate_toml((task / "task.toml").read_text())

    (out / "schedule.json").write_text(json.dumps(ids))
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "repo": ULTRATERMINAL_REPO,
                "revision": ULTRATERMINAL_REVISION,
                "split": "hard",
                "n_tasks": len(rows),
                "scheduled_rows": len(ids),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--tasks", type=pathlib.Path, default=pathlib.Path(__file__).with_name("train_tasks.txt"))
    args = parser.parse_args()
    prepare(args.out, args.tasks)
