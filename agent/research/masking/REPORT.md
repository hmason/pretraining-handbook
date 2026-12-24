# Does excluding unused output rows remove the 384-entry tokenizer's advantage at fixed shape?

**Proxy decision — full384.** Lower bits per byte is better. Positive gains favor the candidate. Positive group changes indicate a regression.

An output class can absorb probability even when it never occurs as a correct label. Masking removes that competition while retaining the same physical head.

## Before measuring

Masking will help 320 entries but leave 384 ahead by at least 0.01 bits per byte on average.

Competing account — The unused classes explain the whole difference. Excluding them will bring 320 within 0.01 of 384 or reverse the ranking.

Compare against unmasked320 for 30 updates per fit. Require at least 0.01 mean improvement, a gain on every seed, and at most 0.05 mean regression per group.

## Evidence

Paired seeds in order — [11, 22, 33, 44].

| Arm | Mean BPB | Gain | Gains by seed | Group changes | Decision |
|---|---:|---:|---|---|---|
| unmasked320 | 1.6283 | +0.0000 | +0.0000, +0.0000, +0.0000, +0.0000 | code +0.0000, prose +0.0000 | baseline |
| masked320 | 1.5962 | +0.0321 | +0.0319, +0.0346, +0.0329, +0.0290 | code -0.0402, prose -0.0255 | eligible |
| full384 | 1.5403 | +0.0880 | +0.0482, +0.1303, +0.0575, +0.1160 | code -0.1292, prose -0.0547 | eligible |

## Limits and next test

These development scores select a candidate for further testing. Paired seeds leave uncertainty about transfer to new data and scale. Review the proposed explanation against the actual contrasts before generalizing.

Repeat on unseen document families and hold bytes constant separately to test whether coverage explains the residual difference.

[Frozen inputs](plan.json) · [Events](events.jsonl) · [Decision data](decision.json)
