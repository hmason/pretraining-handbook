---
name: llm-monitor
description: Monitor a training job for lost progress, rank skew, stalled input or incomplete checkpoints.
---

# Monitor progress across replicas

1. Reconstruct intended global positions per update from data replicas, accumulation and context. Compare logged throughput over matched windows.
2. Inspect rank times and last completed collective, queue delays and completion manifests. Distinguish a slow checkpoint from a deadlock. Preserve the last complete snapshot.
3. Report useful throughput, budget remaining and the earliest anomalous step. Recommend a diagnostic before any destructive restart.

**Watch for this.** Offline replay does not verify network recovery.

In the handbook checkout, consult [Chapter 25](../../../25-distributed-training.md) and the [reference code](../../../code/recovery.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
