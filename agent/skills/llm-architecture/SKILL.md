---
name: llm-architecture
description: Compose or compare decoder mixers, channel layers, normalization and shared depth in the CPU lab.
---

# Test a proposed block against an oracle

1. Check compatibility for the precise code path. Count unique weights, executed layers and cache separately. Mark support unknown when evidence is absent.
2. Use the composition recipe for a custom stack. Check suffix causality, finite gradients, hidden state resets and a dense reference where available. Test task-only router gradients.
3. Compare loss and measured time at equal tuning effort. Explain which bottleneck changed and what would invalidate the proxy result.

**Watch for this.** Learned positions in Tiny differ from the RoPE GPT.

In the handbook checkout, consult [Chapter 23](../../../23-architecture-lab.md) and the [reference code](../../../code/architectures.py). See [commands and data formats](../../operations.md). If used separately, locate these files relative to the handbook root.

Explain the starting expectation, what changed and how that affects the human's decision. Keep measurements and proposed work distinct.
