# Atlas repair matrix

This project turns seven pinned Atlas coding traces into reusable Harbor tasks. Each of six solver configurations attempts every source task and then attempts every accepted environment in an independent OpenEnv episode.

[Private dashboard](https://huggingface.co/spaces/burtenshaw/agent-artifacts) · [Results on the Hub](https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/main/atlas/results.md) · [Method and calibration](https://huggingface.co/spaces/burtenshaw/agent-artifacts/blob/main/atlas/method.md)

| Component | Version or setting |
| --- | --- |
| Dataset | `burtenshaw/traj2env-atlas` at `7d3f7b421d9d06b9c5a625661b1dbb13c29fdf59` |
| Harnesses | Pi 1.10.0 and OpenCode 1.19.6 |
| Models | `thinkingmachines/Inkling-2-Mini`, `Qwen/Qwen4-35B-A3B`, `zai-org/GLM-5.3-Flash` |
| Router | Hugging Face Inference Providers, DeepInfra |
| Packages | Repo2RLEnv 0.9.8, Harbor 0.27.0, OpenEnv Core 0.3.0, atif-scan 0.8.24 |
| Limits per trial | 48 model requests, 60 project actions, 900 seconds of harness time, 32,768 tokens per response, temperature 0.2 |
| Inference ceiling | USD 500 across all probes, pilots, retries and matrix calls |
| Runtime used | Python 3.12.16, Node 24.24.0, Debian AMD64, Docker in offline QEMU guests |

The primary design has 42 newly generated trajectories and 49 environment slots including the seven originals. The fresh matrix has 294 slots. The six calibration pilots used a smaller response cap. They are stored separately and have no effect on the scores. No Hub Job or paid GPU is part of the run.

## Read the results

The Files tab contains `atlas/results.md`, individual traces, controls, verdicts, task ZIPs, the standalone `atlas.html` and a packaged offline viewer. Each snapshot includes four result CSVs and a per-request usage ledger. The scores CSV reports raw passes over attempts, equal weighting by distinct starter, and a comparison limited to environments where all six cells have a grade. The combined Harbor ZIP is published once all environments pass their controls. After the complete audit, the full report ZIP adds a local viewer with relative links to every normalized trace, control, task and verdict. Extract the entire archive before opening the viewer.

- A **starter** consists of the working directory, check command and exact initial files. Its SHA-256 fingerprint identifies repeats. The same task can occur many times with different proposed fixes.
- **Agent repair** means Repo2RLEnv found a failing check followed by a successful repair in that agent's trace.
- **Reference continuation** means the submitted files still failed. The separate continuation keeps the recorded prefix and appends only the pinned reference changes and a measured check. The agent retains its original reward. The direct rejection and the original trace stay available.
- **Verified** means the reconstructed repair passed twice, a no-op scored zero and a change to the protected check scored zero. The bundled task retains the library's default generation metadata. Control evidence and independent solver judgments live outside the task.
- Each fresh grade comes from the independent Repo2RLEnv verifier in a separate container. Only the submitted project files reach it. Verifier code and reference fixes are hidden from the solver. A repeated-call guard or a limit triggers grading of the current project. Infrastructure errors stay separate.
- With seven source problems and one attempt per solver per environment, observed differences are descriptive. The trials do not estimate performance on unrelated repositories.

## Inspect or recover a completed experiment

Keep private material in a restricted directory. Source control excludes `private/`, VM disks, keys, native logs and the spend ledger. The workspace holds alternating result checkpoints, the latest checksum and a separate source archive. Checkpoints include the per-task files, normalized ATIF records, grades, controls and a SQLite backup. They omit native CLI output, secrets and the original dataset downloads.

Use a clean project directory and an authorized Hub login supplied securely to the controller. The Hub account is checked before private reads and writes. The project has no stored token.

```sh
umask 077
uv sync --frozen --python 3.12
source .venv/bin/activate
python -m atlas.restore
python -m atlas.restore --restore
python -c 'from atlas.spec import fetch; fetch()'
python -m atlas.audit --complete --scan
python -m atlas.publish
```

The first restore command checks the archive in a temporary directory. The second refuses a nonempty `private/` directory. Omit both when starting from an existing local run. During a partial run omit `--complete` to verify the available records. The local publisher writes `private/publication/atlas.html`. It contacts the Hub only with an explicit `--publish` argument.

## Reproduce a run

A new complete run incurs provider charges. Use a new private output area only for a separately authorized run. Resuming this experiment requires its existing ledger and complete checkpoints. The harnesses require Linux Landlock v6, libseccomp, the pinned native clients on the controller's system PATH and Node. The local harness processes have fresh homes, no Hub credential and access to the controlled project tool. The provider gateway binds to loopback, restricts each trial to its selected model and reserves the worst-case charge under a shared transaction lock.

For a new run fetch the pinned sources and inspect them first.

```sh
python -c 'from atlas.spec import fetch; fetch()'
python tools/check_sources.py
python -m pytest -q
ruff check atlas tests tools vm/*.py
```

### Offline Docker

In this workspace the guest runs as an unprivileged process. The fetcher uses Debian package checksums and verifies the signed Docker index. Start the guest from the project root in its own terminal. The bootstrap needs the Debian package indexes and standard system utilities, including GnuPG, OpenSSL and e2fsprogs.

```sh
mkdir -p vm/tmp
(cd vm/tmp && python ../fetch.py)
bash vm/launch.sh
```

In the controller shell, use an activated Python 3.12 environment. The helper builds a minimal root filesystem with pinned pytest, standard library files, Git and tmux. The environment file selects the daemon and the shared scratch directory. The guest has no outbound network. Its read-only scratch mount lets the stock Repo2RLEnv controls read submissions.

```sh
source vm/tmp/docker.env
docker info
(cd vm/tmp && uv pip install --target pydeps pytest==8.4.2 && python ../offlinebase.py)
docker buildx build --load --network=none -t atlas-offline-py:3.12 vm/tmp/base
```

Optionally start a second guest using `bash vm/launch.sh second` in another terminal. With the first daemon selected, transfer the base image once.

```sh
docker image save atlas-offline-py:3.12 | (source vm/tmp/second/docker.env && docker image load -q)
```

### Stages

The following commands show a single seed. Replace `template` with `preview`, `catalog`, `telemetry`, `queue`, `history` or `cache` for the other tasks. The seeds and all valid IDs are defined in `atlas.spec.plan()`. Use an activated controller shell with its Docker environment selected for every stage.

```sh
python -m atlas.convert template--original
python -m atlas.matrix --workers 2 template--{pi,opencode}-{inkling,qwen,glm}
python -m atlas.derive template--{pi,opencode}-{inkling,qwen,glm}
python -m atlas.evaluate --workers 3 template--original template--{pi,opencode}-{inkling,qwen,glm}
```

Each batch is explicit. Completed IDs are skipped. The evaluation command checks for a verified task and rebuilds its offline image if it is absent on the selected daemon. For generation use the daemon where the original was built, or call `atlas.execution.ensure_image` for that original before launching. Different workers must own disjoint trial IDs. Use `--retry` on the matrix command only after diagnosing an interrupted process or provider error. Legitimate zero rewards are final. A missing usage report keeps the charge reservation. The ledger includes failed attempts in per-run cost.

```sh
python -m atlas.checkpoint
python -m atlas.restore
python -m atlas.audit --scan
python -m atlas.publish
```

The audit compares normalized writes with independent ATIF replay, verifies starter and final digests against the grader, checks the protected files, inspects Harbor task folders and controls, checks unique session IDs and reconciles the spend ledger. Use `python -m atlas.audit --complete --scan` for the final 336 trials. Release only to the agreed private static Space. A publish checks the account, private status and current parent commit. The HTML, tables and archives are generated from a single snapshot.

```sh
python -m atlas.publish --publish "Refresh Atlas results"
python tools/live.py
python -m atlas.verify_release --complete
```

The live check compares the authenticated deployment with the local files. The release verifier checks the Git or LFS object identity of every published file, reconstructs the archived Harbor tasks and follows every offline evidence link. Omit its `--complete` flag for a partial release. The optional `tools/view.cjs` and `tools/interactive.cjs` use the workspace's bundled Chromium and Playwright to test the offline dashboard.
