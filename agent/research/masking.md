# Can unused output rows explain the tokenizer reversal?

## Plan recorded before the follow-up · 2026-12-24 12:33 UTC

**Decision and baseline.** The [earlier comparison](../tokenizer-case.md) found a roughly 0.09 bits/byte advantage for 384 over 320 at fixed shape. Both had a 384-row output head. A softmax divides a target score by the sum over all classes, even classes the smaller tokenizer can never emit. As a scale check, uniform logits give log₂(384/320) ≈ 0.263 extra bits per token. Training can shrink this penalty.

**Prediction and rival.** Masking the unused 64 rows during training and evaluation should help the smaller model. I predict the 384-entry model will still beat the masked model by at least 0.01 bits/byte averaged across seeds. The rival is that the unused rows explain the entire gap. If the difference closes, the old comparison cannot support selecting by coverage alone.

**Design.** Use the [frozen specification](../recipes/masking.json). Reproduce the original treatment on seeds 11 and 22, then challenge it on 33 and 44. Hold the head, training steps, model, ordered fixture and validation bytes fixed. Compare masked against unmasked on identical 320 streams. The 384 stream covers more text. This test cannot isolate every cause of a remaining gap.

**Cost and checks.** Twelve CPU fits of 30 updates each. Verify masked probabilities and gradient isolation, and compare hashes and baseline scores before interpreting the outcome. A mismatch invalidates the historical comparison. The proxy selection rule requires a mean gain, agreement in direction across seeds and bounded mean slice regressions. This is separate from testing the mechanism.

## Evidence and revision · 2026-12-24 12:35 UTC

**Implementation check.** Invalid rows received zero softmax mass and zero task gradient. Valid rows retained a nonzero gradient. The historical 320 and 384 unmasked runs on seeds 11 and 22 matched the [original records](../../results/cpu.jsonl) on training stream digest, token count, parameter count and score. All four masked streams matched their unmasked 320 controls.

**Observation.** [Twelve runs](masking/REPORT.md) used the full 360-update budget. Masking improved the 320 model by 0.0321 bits/byte on average. The remaining masked-320 minus full-384 differences were +0.01634, +0.09569, +0.02463 and +0.08699 on seeds 11, 22, 33 and 44. Lower is better. The two fresh seeds support the direction but the effect size varies substantially.

**What changed.** The original ranking survived. Unused output rows mattered enough to change our estimate of its size. The mean gap fell from 0.0880 to 0.0559 bits/byte. Masking changed training and scoring together. We cannot tell how much came from changing the learned weights versus reallocating probability at evaluation. Additional text coverage and different segmentations still vary together.

**Decision.** Advance 384 for this 30-update CPU fixture only. Keep a masked 320 control for future comparisons. The one-pass question remains separate. A different language, domain, model size or actual wall-clock limit merits a fresh test.

**Try a prediction.** If we mask only during evaluation of a frozen model, can the loss on valid targets get worse? With unchanged logits for valid IDs, removing other terms from the softmax denominator can only maintain or increase the probability of the target. For a separately trained masked model, the valid logits can also change. The next test should score the same unmasked checkpoint both ways, then compare to a model trained with the mask. No such attribution is claimed here.

## Reproduction · 24 December 2026

The runner subsequently gained progress narration and per-trial file digests. [Initial events](masking/first-events.jsonl) preserve the original measurement times. The [verification replay](masking/events.jsonl) gave the same decision data. This checks implementation consistency. The count of independent training seeds remains four.
