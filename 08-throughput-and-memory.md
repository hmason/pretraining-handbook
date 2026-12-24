## Chapter 8 — Throughput and memory

At fixed shape, 10% more throughput buys 10% more tokens. Under C ≈ 120N², a 10% compute gain buys about 4.9% more parameters. Measure MFU, apply the standard speed-ups in order, benchmark each one, and use the memory techniques only when the model would not otherwise fit.

### 8.1 Measure MFU

```latex
\text{MFU} = \frac{6\,N \times \text{tokens/s}}{\text{peak FLOP/s}}
```

Use the bf16 dense tensor peak with FP32 accumulation from the spec sheet. Log tokens/s including evaluation and checkpointing, because that is what decides wall-clock. Rough targets: 40–50% on a consumer GPU, 45–55% on an H100 node for a dense model, 55%+ only with fused kernels throughout. MoE models and long contexts run lower.

> **Reference machine.** About 42% MFU (71 TFLOP/s peak, 30 TFLOP/s sustained).

### 8.2 Speed-ups, in the order to try them

1. **bf16 autocast plus TF32** for the remaining FP32 matmuls: `torch.autocast("cuda", torch.bfloat16)` and `torch.set_float32_matmul_precision("high")`.
2. **Fused attention**, through `F.scaled_dot_product_attention(..., is_causal=True)`. Inspect a profiler trace. A fused streaming kernel avoids the full score matrix, but dispatch can fall back to a math implementation.
3. **`torch.compile(model)`.** Fuses elementwise operations (norms, activations, residual adds) and cuts memory traffic; often worth 10–30% on GPT-style models. Compilation takes a minute or two at start-up; keep it out of benchmark timing. Save `model.state_dict()`, not the compiled wrapper's (its keys gain an `_orig_mod.` prefix).
4. **Fused AdamW** (`fused=True`).
5. **A bigger micro-batch**, with less accumulation for the same tokens per update: fewer, larger kernels.
6. **Overlap data loading**: prepare the next batch in a background thread and copy it with `non_blocking=True` from pinned memory.
7. **Fused or chunked cross-entropy**, which avoids materializing the B × T × V logits in FP32. It matters most for large vocabularies.
8. **Shape hygiene**: widths, hidden sizes and the vocabulary as multiples of 64 or 128.
9. **FP8 matmuls** on Hopper and Blackwell GPUs (Chapter 13.5): up to 1.3–1.5× more on large models, with care for stability.

Benchmark each change for 30–100 updates in a scratch directory while the accelerator is otherwise idle. Keep a change only if it holds the loss curve and improves tokens/s.

> **Reference machine.** bf16, TF32, fused attention and fused AdamW are on. `torch.compile` is not yet called by `train.py`, and micro-batch 4 uses 16.1 of 24 GiB, so micro-batch 8 with accumulation 4 (same 32,768-token update) is the next thing to try. Benchmark with `scale/bench_3090.py`.

### 8.3 Fitting bigger models into memory

| Technique | Saves | Costs |
| --- | --- | --- |
| Activation checkpointing (`torch.utils.checkpoint` per block) | Most activation memory | \~30% more compute (recomputed forward) |
| Selective checkpointing (only attention, or every other block) | Part of activation memory | Less recompute than full |
| Smaller micro-batch + more accumulation | Activations, linearly | Lower efficiency below \~4 samples |
| 8-bit Adam (bitsandbytes) | 6 of 16 bytes per parameter | Small risk to stability; ablate first |
| Fused or chunked cross-entropy | The logits tensor | A dependency or custom code |
| CPU optimizer offload | Optimizer state off the accelerator | PCIe-bound and slow; last resort |
| Sharding across GPUs (FSDP) | Everything, divided by the number of GPUs | Communication (8.4) |

Before reaching for these, check the compute: a model that only fits with all of them is often one you cannot train to a useful number of tokens anyway (Chapter 6.3).

> **Reference machine.** With these, a 1B model fits on the 3090, but it would need about 2.5 months to train compute-optimally. The binding limit there is compute, not memory.

### 8.4 When you add GPUs

- **Data parallel (DDP):** each GPU holds a full copy and processes different batches; gradients are all-reduced every update. Near-linear speed-up while the model fits on one GPU. Over PCIe without NVLink, keep accumulation high so the all-reduce happens rarely, and skip the all-reduce on non-final micro-batches with `model.no_sync()`.
- **FSDP / ZeRO:** shards parameters, gradients and optimizer state across GPUs, so the model only needs to fit across them all together. Wants fast intra-node links.
- **Tensor and pipeline parallel:** split single layers or layer ranges across GPUs. They need fast interconnect and only matter at multi-billion scale.
- **Expert parallel:** places different MoE experts on different GPUs (Chapter 16.4).

The training loop changes little: wrap the model, give each rank its own slice of the window order (the reference implementation's `Windows` takes `rank` and `world`), and save checkpoints from rank 0, or sharded from every rank. Chapter 13.5 does this in full with FSDP2 and sharded checkpoints.

### Exercises

1. Measure tokens/s for your model with and without `torch.compile`, and at three micro-batch sizes.
2. Profile one training step with `torch.profiler` and list the five most expensive kernels.
3. Find the largest model that fits on your accelerator with and without activation checkpointing, and compute how long each would take to train compute-optimally.

**Advanced lab** · [25 · Distributed training that survives interruption](25-distributed-training.md)
