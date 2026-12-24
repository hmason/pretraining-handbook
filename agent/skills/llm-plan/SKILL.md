---
name: llm-plan
description: Choose a training budget and falsifiable objective for a proposed LLM run.
---

# Frame the workload and price the next decision

1. Ask what deployment mistake would outweigh a lower development loss. Record a protected slice and the minimum gain before ranking candidates.
2. Compute N and D at three points on the same budget using Chapter 6. Separate training, search, evaluation, failure reserve and inference. Replace peak rates with a representative sustained measurement.
3. Return a cost range and the smallest proxy that could change the recommendation. If the optimum is on a grid boundary, widen the grid before extrapolating.

**Watch for this.** 6ND omits attention and repeated applications.

In the handbook checkout, consult [Chapter 20](../../../20-experiments.md) and the [reference code](../../../code/fit_scaling.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
