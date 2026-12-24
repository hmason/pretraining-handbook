---
name: llm-posttrain
description: Compare supervised, preference and verifiable-reward objectives from a common base model.
---

# Check whether a reward improves the task

1. Start with a frozen base and a hidden task family. Encode trusted role IDs separately from literal text and verify the shifted answer mask.
2. Run the objectives lab. Check empty masks, detached reference scores, zero-variance groups and gradients. Account for rejected generations and verifier cost.
3. Contrast reward, hidden success and forgetting. State how a weak checker could select the wrong policy.

**Watch for this.** Training prompt success is not held-out transfer.

In the handbook checkout, consult [Chapter 26](../../../26-post-training.md) and the [reference code](../../../code/objectives.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
