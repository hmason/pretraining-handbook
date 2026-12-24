---
name: llm-export
description: Export a reference GPT checkpoint and verify tokenizer, logits, cached generation and serving behavior.
---

# Preserve predictions across runtimes

1. Compare checkpoint tokenizer identity and reserved IDs before conversion. Choose a fresh destination and preserve the original precision reference.
2. Run the export integration test. Compare ordinary IDs, logits and cached greedy tokens before changing precision. Measure first-token and decode latency separately.
3. Report runtime revision, dtype, maximum error and measured memory. With divergent tokens inspect logit margins and position offsets.

**Watch for this.** A successful load cannot certify semantic equivalence.

In the handbook checkout, consult [Chapter 18](../../../18-running-the-model.md) and the [reference code](../../../code/export_hf.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
