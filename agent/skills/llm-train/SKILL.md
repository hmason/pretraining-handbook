---
name: llm-train
description: Launch or resume an authorized pretraining run using verified inputs and a recoverable checkpoint.
---

# Train and recover a checkpoint

1. Verify the independent manifest digest, available memory, optimizer settings, data order and intended token count. Keep the original run directory intact.
2. Use the lab trainer for a short intentional non-interval stop. Confirm the next batch and weights against an uninterrupted run before extending the schedule.
3. Return a checkpoint path, budget spent and next comparison step. State which parts of replay require fixed hardware.

**Watch for this.** A verified manifest can still describe the wrong dataset.

In the handbook checkout, consult [Chapter 7](../../../07-the-training-loop.md) and the [reference code](../../../code/ref_gpt.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
