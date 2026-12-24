# Can one shared block replace two distinct blocks at fixed operation count?

**Proxy decision — distinct.** Lower bits per byte is better. Positive gains favor the candidate. Positive group changes indicate a regression.

Reuse reduces the number of stored weights, while a forward pass still applies two blocks.

## Before measuring

Sharing will reduce parameters but increase loss on at least one seed.

Competing account — The templates are simple enough that a shared block matches both layers.

Compare against distinct for 8 updates per fit. Require at least 0.01 mean improvement, a gain on every seed, and at most 0.05 mean regression per group.

## Evidence

Paired seeds in order — [11, 22].

| Arm | Mean BPB | Gain | Gains by seed | Group changes | Decision |
|---|---:|---:|---|---|---|
| distinct | 2.8362 | +0.0000 | +0.0000, +0.0000 | code +0.0000, prose +0.0000 | baseline |
| shared | 2.9449 | -0.1088 | -0.1251, -0.0924 | code +0.0448, prose +0.1605 | mean gain below threshold, gain absent on at least one seed, prose regression |

## Limits and next test

These development scores select a candidate for further testing. Paired seeds leave uncertainty about transfer to new data and scale. Review the proposed explanation against the actual contrasts before generalizing.

Repeat on held-out source families and compare measured latency at matched quality.

[Frozen inputs](plan.json) · [Events](events.jsonl) · [Decision data](decision.json)
