<img src="assets/icon.svg" width="64" height="64" alt="">

# Atlas template repair

The [Harbor task](tasks/uc6-template-atlas-cfde8c1a/instruction.md) starts with the Python
renderer from the [UltraCyber demonstration](examples/atlas-demo.json). The agent
edits `/app/app.py` to substitute flat placeholders, escape HTML and validate links while
preserving the function signature and output format. The full request is in
[`/app/README.md`](tasks/uc6-template-atlas-cfde8c1a/environment/before/README.md).

The example preserves all eight messages. Its source metadata omits the private thread
link and machine path. The original source hash in the recorded trajectory and
validation report matches `source.original_example_sha256` in the portable copy.

## Run the task

Start Docker and run these commands from the project root with [uv](https://docs.astral.sh/uv/)
installed. The first run downloads the tools and builds the image. Harbor runs the agent
and verifier offline in separate containers.

```sh
task=tasks/uc6-template-atlas-cfde8c1a
uvx --python 3.12 --from harbor==0.27.0 harbor run -p "$task" -a oracle --env docker
uvx --python 3.12 --from harbor==0.27.0 harbor run -p "$task" -a nop --env docker
```

The oracle applies the reference solution. The no-op agent leaves the starter unchanged.
The verifier restores the test file and awards 1 only when all 25 tests pass. The
[local results](validation.json) include both Harbor runs and two additional submissions
graded with Repo2RLEnv's separate Docker verifier.

| Submission | Tests passed | Reward |
|---|---:|---:|
| Reference solution | 25/25 | 1 |
| Unchanged starter | 6/25 | 0 |
| Reference with support for `mailto:` removed | 24/25 | 0 |
| Starter with the test file replaced | 6/25 | 0 |

These controls ran on Linux ARM64. The [latest benchmark](benchmark/cap64k/README.md)
gives five recent models up to 65,536 output tokens per attempt. It uses the same
prompt and tests as the [8,192-token](benchmark/recent/README.md) and
[6,144-token](benchmark/README.md) runs. Each run covers this one task on ARM64
with 25 one-shot attempts through Hugging Face Inference Providers. The generated
evaluation label remains `unverified`.

## Rebuild from the replay

The scripted demonstration only compiled and imported the revised module.
[Repo2RLEnv's repair pipeline](https://huggingface.github.io/Repo2RLEnv/pipelines/trajectory_to_env/)
looks for the same check failing before an edit and passing afterward. To supply that
evidence, [the recorder](replay/record.py) ran [new tests](replay/checks.py) in Docker
against the exact file contents from the original read and write calls. It saved the
results in an [ATIF v1.7 trajectory](trajectories/uc6-template-atlas.json), the
Agent Trajectory Interchange Format. The timestamps and pytest output belong to this replay.

To reproduce the bundle from that trajectory, generate into a fresh directory.

```sh
out=$(mktemp -d)
uvx --python 3.12 --with atif-scan==0.8.24 --from repo2rlenv==0.9.8 \
  repo2rlenv generate --config trajectory-to-env.yaml --out "$out"
cat "$out/report.json"
diff -qr tasks "$out"
```

To record a new replay after changing the tests, run the following command first.
It replaces the saved trajectory with new execution times and output. Regenerate the
bundle and repeat the controls for that revision.

```sh
uv run --no-project --python 3.12 --with harbor==0.27.0 python replay/record.py
```

The [generation report](tasks/report.json) records the scanner gate and the accepted
candidate. The [configuration](trajectory-to-env.yaml) selects the native Docker platform.
The generated verifier uses [Repo2RLEnv 0.9.8](https://github.com/huggingface/Repo2RLEnv/tree/4f88f4f55b3efd103070da0ffbbdaf6e53105f62)
under its [Apache 2.0 license](licenses/Repo2RLEnv.txt).

## Review the multi-file repairs

The [Hub index](https://huggingface.co/datasets/burtenshaw/traj2env-atlas#repair-trajectories)
links Atlas and six [multi-file replays](trajectories/). Each new replay uses a single
recorded UltraCyber solver response. The recorder reads the original inputs, adds the
project tests, runs them in Docker and applies the changed file blocks. It then runs
the same tests again. The timestamps and tool observations describe that replay.

For example, the [catalog repair](trajectories/cyber-fixed-iceberg-4520-ts-g1.json)
changes three Python modules. Step 13 shows the initial failures, steps 14 through 16
apply the edits and step 17 shows all 11 tests passing. To generate this task, point
`source.path` in a copy of the Atlas configuration at the trajectory.

```sh
out=$(mktemp -d)
sed 's/uc6-template-atlas.json/cyber-fixed-iceberg-4520-ts-g1.json/' \
  trajectory-to-env.yaml > "$out/catalog.yaml"
uvx --python 3.12 --with atif-scan==0.8.24 --from repo2rlenv==0.9.8 \
  repo2rlenv generate --config "$out/catalog.yaml" --out "$out/tasks"
cat "$out/tasks/report.json"
```

To record all six again, use the project checkout containing
`runs/ultra-cyber/ws3-complexify` and a fresh output directory. The
[recorder](replay/record_complex.py) checks the source messages, recorded solutions
and test counts against the project bundles. The [notices](licenses/trajectories/)
accompany the source excerpts.

```sh
uv run --no-project --python 3.12 --with harbor==0.27.0 \
  python replay/record_complex.py /path/to/harness-adapters-data "$(mktemp -d)/trajectories"
```
