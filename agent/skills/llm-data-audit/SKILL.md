---
name: llm-data-audit
description: Characterize an unfamiliar language corpus and check lineage, overlap and retention risks before processing.
---

# Inventory sources and holdouts

1. Identify snapshot, permissions, source family, stable IDs, related editions and intended splits. Work from a restricted manifest when text is sensitive.
2. Run the local data audit on an authorized JSONL sample. Compare byte and document shares. Review low-volume languages, boilerplate, damaged formatting and contamination controls by hand.
3. Return a retention and overlap report with blind spots. Detecting no exact duplicates leaves near copies and translated answers unresolved.

**Watch for this.** Never train on a sealed test split during selection.

In the handbook checkout, consult [Chapter 21](../../../21-corpus-engineering.md) and the [reference code](../../../code/corpus.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
