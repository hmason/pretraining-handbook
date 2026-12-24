---
name: llm-data-clean
description: Construct and validate a repeatable cleaning, deduplication and packing policy for language data.
---

# Preserve useful structure through cleaning

1. Give raw, comparison and training views separate identities. Preserve tabs, math signs, case and identifiers in the training view.
2. Use clean with a new directory for exact matches. Label near matches separately. Test positive controls at every stride offset and review connected duplicate families before deleting unique passages.
3. Compare accepted and rejected records by source. Replay a damaged shard and verify the cursor. Report the retained coverage and any useful losses.

**Watch for this.** A normalized comparison key can conflate meaningful source differences.

In the handbook checkout, consult [Chapter 21](../../../21-corpus-engineering.md) and the [reference code](../../../code/pipeline.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
