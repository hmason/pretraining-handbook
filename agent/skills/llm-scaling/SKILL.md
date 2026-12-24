---
name: llm-scaling
description: Size a larger model from measured hardware rates and a controlled ladder of proxy budgets.
---

# Forecast a larger run and assess regret

1. Group runs by recipe and precision. Identify repeated budgets. Reserve the largest comparable budget as a forecast check.
2. Fit the loss curve on smaller budgets and compare against the holdout. Use several N,D pairs per budget if selecting a token ratio. Include active and total MoE costs separately.
3. Return prediction errors, sensitivity and a cost range. If data are inadequate, propose the cheapest missing measurement.

**Watch for this.** A single fixed-ratio curve cannot identify optimal tokens per parameter.

In the handbook checkout, consult [Chapter 6](../../../06-scaling-laws-and-sizing-the-run.md) and the [reference code](../../../code/fit_scaling.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
