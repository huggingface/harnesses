# Atlas · trajectory to environment

Atlas turns recorded Python repairs into executable [Harbor tasks](TEMPLATE.md).
Each agent receives an unfinished project and public examples. A separate verifier
runs hidden tests against its final files. A pass requires every check to succeed.

The initial benchmark recorded **263 passes in 294 attempts** across 49 environments.
Those environments had nine distinct starting projects. We chose the three with the
lowest pass rates and added one requirement per round for six rounds. The agents
passed **149 of 216** attempts on the resulting 36 tasks.

## What the tasks ask agents to do

Each family starts with a repair and grows into a workflow. The table shows where
agents had trouble finishing. A failed edit attempt counts as no edit if the
project tool never accepted a source change.

| Family | Example requirements | Passed | Edited and failed | No edit |
| --- | --- | ---: | ---: | ---: |
| Queue | Expire messages, schedule retries and choose delivery plans under a spending limit | 35 | 7 | 30 |
| Catalog | Determine whether a database update landed, schedule repairs and reconcile credits | 55 | 10 | 7 |
| Telemetry | Redact events, pack them into byte-limited messages and resolve conflicting receipts | 59 | 3 | 10 |

Each round creates two variants per family. One extends the workflow and one
tightens a rule. Both keep every earlier requirement and start from unfinished code.
Inkling-2-Mini, Qwen4-35B-A3B and GLM-5.3-Flash each get one fresh attempt in Pi and
one in OpenCode. After all 36 grades arrive, the variant with fewer passes advances.
Ties use the lower fraction of checks passed, then task ID.

Passes fell from 95/108 in rounds 1–3 to 54/108 in rounds 4–6. Of those 41 lost
passes, 33 correspond to the rise in attempts without an accepted edit.
On 22 tasks some configurations passed and others failed. Only four had the same
split by model in both clients. All four involved the catalog. One attempt per
combination and shared code across rounds limit conclusions about model rankings.

## Inspect the evidence

Download the HTML files and open them in a browser. They work offline. The three
studies have separate denominators. Later attempts never replace a frozen grade.

| Study | Evidence | What it covers |
| --- | --- | --- |
| Six rounds | [Interactive overview](reports/atlas/overview.html) · [Frozen results](reports/atlas/snapshot.json) | All 216 grades, parent choices, timing and independent replay totals for 36 images and 180 controls |
| Unchanged submissions | [Findings](reports/unchanged/findings.md) · [Case explorer](reports/unchanged/index.html) · [Trial table](reports/unchanged/trials.csv) | 47 original failures, each retried under three conditions. A fresh attempt with the original settings passed 19 of 47. |
| Response limits | [Analysis](reports/token-budget/report.md) · [Comparison](reports/token-budget/comparison.html) · [File guide](reports/token-budget/guide.md) | A separate 540-trial study of nine earlier tasks, five versions and two per-response token limits |

The [coverage audit](reports/unchanged/faults.csv) found that 33 of 42 deliberately
chosen faults passed the original tests. Extra checks caught all 42. On the 19 affected
tasks, [all 54 historical passes](reports/unchanged/historical-passes.csv) and all
59 diagnostic passes also passed the extra checks. Both previously unsolved tasks
had a [successful diagnostic submission](reports/unchanged/solver-evidence.csv).

## Verify a checkout

From the repository root, run the commands below. The check uses
Python 3.10 or later and the standard library. It checks hashes, recomputes scores
and selections, matches the interactive overview to every grade and checks the
diagnostic and token-budget cohorts. It makes no network or model requests.

```sh
cd data/traj2env
python3 -I -B reports/verify.py
```

The [template guide](TEMPLATE.md) covers the scripted example, seven ATIF
repair replays, the original one-shot benchmark and a local Harbor rebuild.
The [runner](runner/README.md) contains the baseline code. Its
[Tasksmith stages](runner/atlas/evolution/) and [HF Jobs tools](runner/cloud/README.md)
implement the six-round study. The [diagnostic patches](diagnostics/README.md)
are separate from that runner.

The runner source matches the tree at `ed94b27bc9b290cdf15562e076397157c9412ecf`.
The [release record](reports/unchanged/frozen-source.json) pins the original results.
The source is included without the runner's Git history. Links to the original
Hub resources require access. Live replay requires the private submissions and
pinned Linux images. Raw trial transcripts, supplemental verifier code,
checkpoints and provider ledgers are excluded. Running new model evaluations
incurs charges.
