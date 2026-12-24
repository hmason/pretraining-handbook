---
name: llm-ablation
description: Design paired ablations and learning-rate sweeps that isolate a proposed model improvement.
---

# Spend equal tuning effort on alternatives

1. Write the effect being estimated. Hold the tokenizer, examples and order constant unless they are the treatment. Define seed pairs and decision thresholds before running.
2. Run both policies on the same grid budget. When the best rates are at an edge, document the uncertainty and expand symmetrically within budget.
3. Report each paired difference, regressions and selection cost. A validation-selected optimum needs a fresh confirmation set.

**Watch for this.** Do not treat checkpoints of one trajectory as independent seeds.

In the handbook checkout, consult [Chapter 24](../../../24-optimization.md) and the [reference code](../../../code/optimization.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
