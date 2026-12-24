---
name: llm-release
description: Evaluate readiness for a model release and document rollback criteria without publishing artifacts.
---

# Decide whether to advance a release

1. Freeze the selected artifact and protected metrics before opening the sealed task suite. Verify provenance and data restrictions.
2. Compare serving precision, tail latency, benign refusals, tool permissions and task regressions under the intended load. Record inconclusive evidence explicitly.
3. Return the release decision, prior compatible artifact, owner and conditions for rollback. Publishing is a separate action.

**Watch for this.** Passing a lab check alone cannot justify a production rollout.

In the handbook checkout, consult [Chapter 27](../../../27-release.md) and the [reference code](../../../code/serving.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
