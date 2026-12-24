---
name: llm-evaluate
description: Measure comparable held-out loss and task regressions for language model candidates.
---

# Evaluate on identical targets

1. Freeze text IDs, templates, context conventions, decoding budget and scorer. Separate the development and sealed release suites.
2. Score identical target bytes. Pair errors by document family. Compare uncertainty over documents separately from retraining seeds. Include the worst protected slice.
3. State whether the measured difference changes the choice and how sensitive it is to the target population.

**Watch for this.** Do not sum sampled nats over unscored bytes.

In the handbook checkout, consult [Chapter 10](../../../10-evaluation-during-pre-training.md) and the [reference code](../../../code/experiment.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
