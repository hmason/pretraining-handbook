---
name: llm-debug
description: Diagnose a specific training, sampling or data failure with a minimal discriminating test.
---

# Find the earliest broken invariant

1. Choose the nearest symptom from the diagnostic registry. Preserve the relevant checkpoint, input identifiers and failing offsets.
2. Change one variable in a scratch replay. Compare the first divergent operation, then reproduce the failure before accepting a proposed fix.
3. Explain what the evidence rules out. Add a regression case and verify the recovered path against its previous reference.

**Watch for this.** Separate a broken measurement from a model regression.

In the handbook checkout, consult [Chapter 17](../../../17-debugging.md) and the [reference code](../../../code/checks.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
