# How to read the exported results

Start with the [analysis](report.md) and [interactive chart](comparison.html). The chart runs offline. Select a task family to compare the two token budgets within it. Choose **Failures** to separate failures before and after the first edit. The [method](method.md) explains the task versions and scoring.

## How to verify the numbers

Extract the archive into one directory and run `python3 -I -B check_results.py` there. The check uses the Python standard library. It verifies the file hashes and recomputes pass counts, lost and gained passes, and the change in each gap from the 540 new trial records. Verifying the exported tables is separate from replaying submissions, which requires the private traces and the pinned Linux image.

Table 1-1 lists the files by unit of analysis. In column names, 32 and 64 denote limits of 32,768 and 65,536 tokens per response. A trial can include many responses. In the trial data, a reward of one means every hidden test passed.

| File | What a row represents |
| --- | --- |
| [Task scores](by-task.csv) | One parent task. Published counts come from selection. Each new count is out of six. |
| [Matched trials](pairs.csv) | One version, task, model and harness at both caps. The columns for originals identify the matching controls. The prior score comes from the earlier experiment. |
| [Trial records](trials.csv) | One graded attempt with its outcome, request counts, actions, usage, test failures and hashes. |
| [Comparisons](comparisons.csv) | One version at a given cap for all trials, a subgroup or a sensitivity check. The budget change and the change in the gap span both caps, so each appears twice. |
| [Long responses](long-responses.csv) | A provider response of at least 32,768 tokens or one with a reported length stop. |
| [Files before long responses](before-long.csv) | A trial with at least one such measured response. Its intermediate score comes from an offline replay of the preceding project state. |
| [Additional tests](supplement.csv) | One passing modification checked on 64 more inputs. |

*Table 1-1. The files cover different units. Only the trial table counts each of the 540 grades once.*

## What do the diagnostic columns mean?

The version labels `steps`, `strict`, `web` and `combined` denote dependent steps, stricter constraints, web sources and packages, and all three together. A gap is the modified score minus the original score within one cap. A positive change in the gap means the modification improved relative to the original at the higher cap. Rates and gaps in the comparisons table use a 0 to 100 scale. The columns `gap_from_no_edit` and `gap_from_edited_failures` use counts and sum to `gap_count`.

The class `earlier` means at least one inherited test failed. A `new_only` failure passes the inherited tests and fails an added test. An `invalid` result denotes a submission that the verifier could not grade as a normal test execution. The `source_writes` column counts successful writes to application files. A write alone says nothing about whether the implementation was correct.

In [trial records](trials.csv), `max_tokens` is the assigned response limit. The `max_actual` column gives the largest measured response on the graded attempt. A value of one in `any_at_limit` means that at least one response used the assigned number of tokens. A length stop comes from the provider's recorded finish reason. Missing usage can leave the actual response length unknown.

The columns `graded_completion_tokens` and `graded_prompt_tokens` total reported usage on the graded attempt. The unprefixed totals and costs include any earlier attempts within that job. Charges for separate recovery jobs are reconciled in the [request audit](request-audit.json) and [summary](summary.json). The [frozen plan](freeze.json), [task manifest](manifest.json) and [offline replay](replay.json) provide task and submission hashes.

