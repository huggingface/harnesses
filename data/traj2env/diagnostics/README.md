# Diagnosing unchanged submissions

The [141 diagnostic trials](../reports/unchanged/findings.md) use the
[47 original cases](../reports/unchanged/original-47.csv) that left the project
unchanged. The original [runner](../runner/) remains frozen.

Each patch is independent. Apply one to a fresh copy of the runner. The first
two contain the instrumentation, client behavior and synthetic client fixtures
from the respective jobs. They omit the campaign launcher, private cohort inputs
and separate supplemental grader. Each included file matches its recorded job
input after applying the patch.

| Patch | Purpose |
| --- | --- |
| [paired4](paired4.patch) | Compare a fresh control with a conditional tool schema and bounded continuation. The conditional schema caused missing arguments on Inkling and was rejected. |
| [flat2](flat2.patch) | Use four top-level tool arguments and one bounded continuation. This reduced rejected edits for GLM but caused unrecognized tool calls on Qwen. |
| [compat1](compat1.patch) | Keep both changes off by default. Allow flat arguments for GLM alone and an independent option for one empty-response continuation. |

The compatibility patch is the complete follow-up change. It passed
[scripted tests](../reports/unchanged/compatibility-validation.json) against
the native clients. No scored trial used that combination. The switches are
`ATLAS_GLM_FIELDS=1` and `ATLAS_CONTINUE_EMPTY=1`. The latter requires a
read-only session, a completed response with no visible text or calls, a normal
or length stop, and remaining time, actions and requests.

To inspect the patch from `data/traj2env`, use a temporary directory outside
the checkout.

```sh
scratch=$(mktemp -d)
cp -R runner "$scratch/runner"
patch_file="$PWD/diagnostics/compat1.patch"
(
  cd "$scratch/runner"
  git apply --no-index --check "$patch_file"
  git apply --no-index "$patch_file"
)
```

With the [Linux runner dependencies](../runner/README.md), Pi 1.10.0 and
OpenCode 1.19.6 available, run `python -m pytest -q cloud/diag47_compat_test.py`
from the patched copy. The fixtures use a loopback service. No hosted model is called.
