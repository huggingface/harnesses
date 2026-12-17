# How do we make RL environments harder?

**Combining all three changes reduced success at both token limits.** With 65,536 tokens per response, agents passed 50 of 54 originals and 43 of 54 combined versions. The combined version had fewer passes on seven of nine tasks. Eight still had both passes and failures.

Dependent steps alone were sensitive to the budget. At 32,768 tokens they reduced the pass count by seven relative to the originals. Doubling the limit narrowed that gap to two.

## How much did the budget matter?

I ran nine tasks in five versions with three models and two coding agents. Each configuration ran once at each token limit, for 540 fresh grades. Table 1-1 compares each version with its original at the same cap. Negative gaps mean fewer passes. The last column shows how the gap changed when the budget doubled.

| Version | 32,768 tokens | 65,536 tokens | Gap at 32K | Gap at 64K | Change in gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 44/54 (81.5%) | 50/54 (92.6%) | Baseline | Baseline |  |
| Dependent steps | 37/54 (68.5%) | 48/54 (88.9%) | −13.0 | −3.7 | +9.3 |
| Stricter constraints | 44/54 (81.5%) | 46/54 (85.2%) | 0.0 | −7.4 | −7.4 |
| Web sources and packages | 40/54 (74.1%) | 44/54 (81.5%) | −7.4 | −11.1 | −3.7 |
| All three | 34/54 (63.0%) | 43/54 (79.6%) | −18.5 | −13.0 | +5.6 |

*Table 1-1. Gaps are in percentage points. The limit applies per response. Both groups had 60 project actions, 48 model requests and 15 minutes. No trial timed out.*

Overall, passes rose from 199/270 to 231/270. The higher-budget run alone passed in 58 pairs. The lower-budget run alone passed in 26. The [interactive chart](comparison.html) breaks down pass rates and failures by task family.

## Did the agent get to the hard part?

Failures before any edit fell from 43 to 13. Failures after an edit fell from 28 to 26. That accounts for the 32 additional passes. Three comparisons help explain the difference.

- **Dependent steps.** Runs without an edit fell from 13 to one. Eleven of those 13 had reached the old response limit. Nine of the matching higher-budget runs passed.
- **Web sources and packages.** At the higher limit, these tasks and the originals each had two failures without an edit. After an edit, the web tasks had eight failures and the originals had two. All six additional failures came from that difference.
- **All three changes.** At the higher limit, combined tasks had three additional failures before an edit and four after. Catalogs lost three passes, queues lost four and telemetry matched its original total.

At least 29 higher-budget runs generated more than 32,768 tokens in a single response. One trial had incomplete usage data. I replayed the files as they stood before the first long request in each of the 29 runs. None passed at that point. By the end, 22 passed. Ten of those also passed in a separate run at the lower limit, so the extra tokens may have been unnecessary on a different attempt.

## What should we change next?

Keep the larger budget and combine the changes when you want tasks that agents can still solve intermittently. To isolate the added rule, supply a working implementation of the earlier stages. Of 35 failures on modified tasks at the higher limit, 25 failed an inherited test, nine failed only the added tests and one raised an assertion during import.

A priority-routing task exposed a gap in the tests. The agent used input order where the reference used the order after priority filtering. It passed all 45 graded tests but missed 11 of 64 extra cases. Changing only the ordering in a [temporary copy](order-diagnostic.json) passed all 64. Requiring those extra cases would reduce the higher-budget dependent-step score from 48 to 47. The original grades stand.

## How stable is the result?

The earlier 32,768-token run scored 43/54 on the originals. The fresh one scored 44/54, but 19 individual outcomes changed. The web-only score also moved from 48 to 40 under the same limit. At the higher limit, the web-only and combined versions differed by one pass. One trial per configuration gives little basis for ranking them.

Removing the queue parent questioned in the earlier review leaves 44/48 originals, 43/48 dependent-step trials and 39/48 combined trials at the higher limit. The [method](method.md) covers selection, sources and scoring. This experiment measured task completion. No model was trained.

## Verification and cost

The [main job](https://huggingface.co/jobs/burtenshaw/6b22dcf60b2303e8158c4c15) saved 538 grades, then stopped because two provider interruptions left trials ungraded. A [recovery job](https://huggingface.co/jobs/burtenshaw/6b22ece8ecc075d8acb635d5) completed those two. All 540 grades reproduced offline, including the failed test names. Of 336 passing modifications, 335 passed all 64 extra cases. No graded outcome was replaced.

Metered inference cost $11.07 and estimated compute cost $2.49. Including $0.64 reserved for four unresolved requests, the rerun cost **$14.20**. The full study totals **$25.84** against the $100 cap.

See the [nine task comparisons](by-task.csv), [matched trials](pairs.csv), [trial records](trials.csv) and [file guide](guide.md).
