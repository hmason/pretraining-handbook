# Should we replace part of a prose budget with code?

**Proxy decision — prose.** Lower bits per byte is better. Positive gains favor the candidate. Positive group changes indicate a regression.

At fixed training positions a new source can improve one domain by displacing another. Measure both before counting the aggregate gain.

## Before measuring

Adding code improves average loss but worsens prose by more than 0.05 bits per byte.

Competing account — Representation transfer keeps prose within the allowed margin.

Compare against prose for 12 updates per fit. Require at least 0.01 mean improvement, a gain on every seed, and at most 0.05 mean regression per group.

## Evidence

Paired seeds in order — [11, 22].

| Arm | Mean BPB | Gain | Gains by seed | Group changes | Decision |
|---|---:|---:|---|---|---|
| prose | 2.7472 | +0.0000 | +0.0000, +0.0000 | code +0.0000, prose +0.0000 | baseline |
| mixed | 2.4621 | +0.2851 | +0.2793, +0.2910 | code -0.8364, prose +0.1602 | prose regression |

## Limits and next test

These development scores select a candidate for further testing. Paired seeds leave uncertainty about transfer to new data and scale. Review the proposed explanation against the actual contrasts before generalizing.

Vary source fractions at the same token budget, then repeat on disjoint real document families.

[Frozen inputs](plan.json) · [Events](events.jsonl) · [Decision data](decision.json)
