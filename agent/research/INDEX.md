# What should the next experiment teach us?

Start by writing the choice a result could reverse. When deciding between data cleaning and architecture work, for example, find which observed error each intervention could plausibly change. A training log full of timeouts is evidence for a reliability intervention. A systematic loss gap confined to one source is a reason to investigate data or representation first.

[Latest worked study](masking.md) · [Compare recorded studies](../recipes/INDEX.md) · [Create a study](../operations.md)

## Choose the cheapest informative test

| Situation | Next experiment | Stop or change course when… |
|---|---|---|
| A paper reports a large gain | Write down its exact baseline, target workload, budget and changed variables. Reproduce a small numerical example before training. | The reference behavior or the assumed bottleneck cannot be reproduced. |
| Two plausible changes interact | Run neither, A only, B only and both. Compare the gain from A with and without B. | A main effect changes sign across B. Report conditional results. |
| Many configurations compete | Run successive halving at matched updates, carrying a baseline and one randomly selected eliminated arm to the next budget. | Early and later rankings disagree. Expand the budget per arm before pruning more. |
| A few continuous settings dominate | Start with log-spaced rates. For expensive trials, fit a surrogate to development results and prioritize expected improvement per unit cost. Include a space-filling control. | Predictions fail held-out settings, or residual uncertainty exceeds the apparent improvement. |
| A data source is scarce | Compare replacement at fixed positions, then augmentation at added cost. Keep exposure offsets and evaluation families fixed where possible. | The supposed benefit depends on leaking a related source or exceeding a protected loss limit. |
| A new layer saves arithmetic | Time a slow reference and an available optimized path. Profile bytes moved, communication and cache. | Cost moves to another component or the quality floor fails. |
| Two runs nearly tie | Estimate paired differences by independent validation group, then replicate over initialization and data order. | The remaining plausible gain is too small to change the decision, or another trial exceeds the available budget. |

**Worked budget.** Eight candidate settings, two seeds and ten steps cost 160 updates. Retain four settings at 30 steps and two at 90. With fresh starts those rounds cost 240 and 360 more, for 760 total updates. With true continuation under a compatible schedule they add 160 and 240, for 560 total. The CPU runner starts separate studies from scratch. Its resume flag reuses completed fits from the same plan. It cannot turn a short run into a longer one. Account separately for controls and new confirmation seeds.

## Value an extra source

For lower-is-better loss, report baseline minus treatment per billion added positions, per new GB and per additional accelerator-hour when these denominators are positive. When replacing material at fixed positions the change in total positions is zero. Report gain per **replaced** position and the cost of collecting or processing the new material. Track regressions alongside the average. An exposure count from the original document offsets is preferable to inferring uniqueness from token counts.

In the [valuation study](valuation/REPORT.md), adding code improved pooled loss by 0.2851 bits/byte but hurt prose by 0.1602. At the 0.05 protection threshold, gathering a cleaner mix or testing a smaller fraction is rational. The candidate did not pass. A project with a different acceptable loss on prose might choose differently. Two synthetic seeds do not estimate the economic value of a billion real code tokens.

## Preserve negative results and uncertainty

Use a directory for each immutable plan. Run `history` to list the decisions and `brief` to see what changed. Keep negative and inconclusive arms in the report. Link subsequent study notes back to the earlier assumption, identify repeated data and seeds, and record corrections as new dated entries. For the five included studies, first-plan.json and first-events.jsonl preserve the initial measurement sequence. The current plan and trial files come from a verification replay with per-trial digests. All decision summaries matched. This is a reproducibility check under the same conditions.

Use these terms to classify a particular claim. They do not rank entire models.

| Status | Meaning |
|---|---|
| hypothesis | A prediction awaiting an appropriate test |
| derived | Follows under explicit assumptions, such as a memory calculation |
| published | Traceable to a cited result in its reported setting |
| implemented | Code exists, with no assertion about quality |
| unit-tested | A named local invariant has passed |
| proxy-tested | Measured on the small named workload |
| replicated | Confirmed independently under stated variations |
| scale-tested | Measured on the intended deployment or training scale |
| rejected | Failed a stated criterion under documented conditions |

A result can be proxy-tested and rejected. State both the evidence and the decision. Do not upgrade a claim to scale-tested because several small runs agree.

## Handoff

Give the next agent one paragraph in plain language. Include what was expected, the result that matters, the alternative explanation still alive and the observation that would reverse the decision. Point to the plan, latest run and protected slices. Suggest a different workload where the reader can predict the result. The [masking study](masking.md) ends with a worked transfer question.
