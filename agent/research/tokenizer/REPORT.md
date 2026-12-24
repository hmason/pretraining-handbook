# Which of three byte BPE candidates should advance at fixed head shape?

**Proxy decision — large384.** Lower bits per byte is better. Positive gains favor the candidate. Positive group changes indicate a regression.

A tokenizer changes the amount of text covered by a step. The output head is padded and impossible IDs are masked.

## Before measuring

384 entries will beat 320 and 288 on this generated mix.

Competing account — The larger vocabulary leaves rare output classes poorly trained and hurts generalization.

Compare against base320 for 30 updates per fit. Require at least 0.01 mean improvement, a gain on every seed, and at most 0.05 mean regression per group.

## Evidence

Paired seeds in order — [11, 22].

| Arm | Mean BPB | Gain | Gains by seed | Group changes | Decision |
|---|---:|---:|---|---|---|
| base320 | 1.6553 | +0.0000 | +0.0000, +0.0000 | code +0.0000, prose +0.0000 | baseline |
| small288 | 3.2582 | -1.6029 | -1.6544, -1.5514 | code +1.4544, prose +1.7228 | mean gain below threshold, gain absent on at least one seed, code regression, prose regression |
| large384 | 1.5992 | +0.0560 | +0.0163, +0.0957 | code -0.0719, prose -0.0432 | eligible |

## Limits and next test

These development scores select a candidate for further testing. Paired seeds leave uncertainty about transfer to new data and scale. Review the proposed explanation against the actual contrasts before generalizing.

Repeat the comparison at equal text exposure with native heads.

[Frozen inputs](plan.json) · [Events](events.jsonl) · [Decision data](decision.json)
