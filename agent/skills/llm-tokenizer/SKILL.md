---
name: llm-tokenizer
description: Train and select candidate tokenizers with round-trip controls and proxy model comparisons.
---

# Choose a tokenizer under a real constraint

1. Pin segmentation, training sample, reserved IDs and the scoring byte ranges. Exercise controls in ordinary text after reloading.
2. Use the tokenizer recipe with attainable vocabulary sizes. Compare native heads on fixed text separately from fixed positions with unused logits masked. Report source slices and variance across seeds.
3. Recommend an ID map only for the measured budget. Explain why compression may reverse its ranking with a fixed number of updates.

**Watch for this.** Do not compare raw cross-entropy per token across vocabularies.

In the handbook checkout, consult [Chapter 22](../../../22-tokenizer-engineering.md) and the [reference code](../../../code/segmentation.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
