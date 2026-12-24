# Does sharing keys and values preserve quality at this width?

**Proxy decision — dense.** Lower bits per byte is better. Positive gains favor the candidate. Positive group changes indicate a regression.

Two query heads sharing keys and values can use less stored state. This CPU implementation expands them for attention, so timing cannot establish a serving gain.

## Before measuring

GQA will stay within 0.1 bits per byte of dense at width 32.

Competing account — Sharing removes features the task needs, and quality drops by more than 0.1.

Compare against dense for 30 updates per fit. Require at least 0.01 mean improvement, a gain on every seed, and at most 0.05 mean regression per group.

## Evidence

Paired seeds in order — [11, 22].

| Arm | Mean BPB | Gain | Gains by seed | Group changes | Decision |
|---|---:|---:|---|---|---|
| dense | 1.6170 | +0.0000 | +0.0000, +0.0000 | code +0.0000, prose +0.0000 | baseline |
| grouped | 1.6658 | -0.0488 | -0.0205, -0.0771 | code +0.0705, prose +0.0312 | mean gain below threshold, gain absent on at least one seed, code regression |

## Limits and next test

These development scores select a candidate for further testing. Paired seeds leave uncertainty about transfer to new data and scale. Review the proposed explanation against the actual contrasts before generalizing.

Measure compact cached decoding and test width 64 before choosing a deployment layout.

[Frozen inputs](plan.json) · [Events](events.jsonl) · [Decision data](decision.json)
