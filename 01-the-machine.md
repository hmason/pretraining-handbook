## Chapter 1 — The machine

Four numbers decide what a machine can pre-train: **sustained training FLOP/s**, **accelerator memory**, **fast storage** and **interconnect**. Measure them before planning anything. Sustained FLOP/s sets how many tokens you can afford (Chapter 6). Memory sets the largest model that fits. Storage sets how many datasets and checkpoints you can keep. Interconnect sets whether more than one accelerator helps. This chapter shows how to measure each one, using the book's reference machine, a single RTX 3090, as the worked example. Chapters 12 and 13 do the same for a Mac Studio and for rented clusters.

### 1.1 Inventory

Write down every component and what it limits. The table is the template; fill in your own machine.

| Component | What to record | What it limits |
| --- | --- | --- |
| Accelerator | Model, count, memory per device, power cap | Model size, micro-batch, throughput |
| Peak bf16 dense FLOP/s | Spec sheet, dense (not sparse), with the accumulate precision you will use | Upper bound on speed |
| Interconnect | PCIe generation, NVLink or equivalent, network between machines | Which kinds of parallelism pay (8.4, 13.5) |
| CPU | Cores and threads | Data loading, tokenization, dedup |
| RAM | Total | Tokenizer training, dedup indexes |
| Fast disk | Size and free space | Token streams, checkpoints |
| Bulk disk | Size | Raw corpora, checkpoint archive |
| Software | Driver, framework and Python versions | What kernels and features you get |

> **Reference machine.** One NVIDIA GeForce RTX 3090 (Ampere GA102), 24 GiB GDDR6X, 420 W cap; \~71 TFLOP/s peak bf16 tensor with FP32 accumulate (spec sheet, approximate); PCIe only, no NVLink. Intel Core i7-6850K (6 cores / 12 threads), 61 GiB RAM. A 500 GB SATA SSD with 38 GB free (92% used) and a 6 TB HDD. Driver 615.71, PyTorch 2.11.0+cu128, Python 3.14.

### 1.2 Sustained FLOP/s: what the accelerator actually does

A dense transformer costs about 6 FLOPs per parameter per training token: 2 for the forward pass, 4 for the backward. So the useful work rate of a run is

```latex
\text{FLOP/s} \approx 6 \times N \times \text{tokens/s}
```

Divided by peak, that is model FLOPs utilization (MFU, Chapter 8.1). Spec-sheet peaks are never reached. A well-tuned dense model reaches 35–50% MFU on one consumer GPU, 40–55% on a datacenter node, and less on new or unusual hardware until kernels mature. For planning, use a measured number: time a large bf16 matmul (Chapter 2.3), then run a short training benchmark of the shape you intend to train (Chapter 8.2). Use the training benchmark's figure, not the matmul's.

> **Reference machine.** The 337M run moves 14,816 tokens/s: 6 × 3.37 × 10⁸ × 14,816 ≈ 3.0 × 10¹³ FLOP/s. That is 30 TFLOP/s, about 42% MFU against the 71 TFLOP/s peak (about 48% counting attention's own FLOPs). The 155M run sustained the same 30 TFLOP/s at 31,535 tokens/s. Everything in Chapter 6 plans from 3 × 10¹³ FLOP/s.

### 1.3 Memory: what fits

With AdamW in mixed precision, each parameter needs 16 bytes of persistent state: 4 for the FP32 weight, 4 for its gradient, 8 for Adam's two moments. Activations come on top and scale with micro-batch × sequence length × width × depth. A rough budget:

```latex
\text{memory} \approx 16N + \text{activations}(B, T, d, L) + \text{framework overhead (1–2 GB)}
```

Measure activations rather than computing them: run two or three micro-batch sizes for a few steps and read the peak allocated memory (`torch.cuda.max_memory_allocated()`). The increase per sample is linear, so two points give the line.

> **Reference machine.** 155M: 2.5 GB persistent, 7.9 GiB peak at micro-batch 4 × 1,024. 337M: 5.4 GB persistent, 16.1 GiB peak. A 1B model has 16 GB of persistent state and needs activation checkpointing and micro-batch 1–2 to fit in 24 GiB. Compute runs out before memory does (Chapter 6.3).

### 1.4 Storage: often the first constraint

Budget three kinds of file:

- **Token streams**: 2 bytes per token at a vocabulary of 65,536 or less (`uint16`), 4 bytes above it. A 10B-token stream is 20 GB.
- **Checkpoints**: about 16 bytes × N with optimizer state, 2 bytes × N for a bf16 weights-only copy. Keep free space for at least two, since an atomic save writes a temporary file before renaming it.
- **Raw corpora and pipeline intermediates**: often 5–20× the final token stream. These can live on slow disk, since they are read once per pass.

The training loop reads random windows from the token stream, so keep the active stream on an SSD; a spinning disk handles random reads badly. Milestone checkpoints and finished runs can go to bulk storage.

> **Reference machine.** The SSD holds 38 GB of data and 28 GB of checkpoints, with 38 GB free. A 6.2B-token stream is 12.4 GB, and a 337M checkpoint with optimizer state is about 4 GB. Before the next run: move finished runs and retired streams to the HDD, keep only the active `train.bin` on the SSD, and leave at least 2× one checkpoint free.

### 1.5 Interconnect

With one accelerator, interconnect does not matter. With several, it decides which parallelism you can use. Data parallelism needs one gradient all-reduce per update, which PCIe handles if gradient accumulation keeps updates infrequent. Sharded training (FSDP) moves parameters every layer and wants NVLink-class bandwidth inside a node. Tensor parallelism needs it absolutely. Between nodes, InfiniBand or RoCE at 400 Gb/s or more per GPU is standard for training clusters. Chapter 8.4 covers the choices and Chapter 13 the cluster case.

### 1.6 Power and heat

A multi-day run is a thermal soak test. Check that the accelerator holds its clocks under sustained load: on NVIDIA hardware, `nvidia-smi -q -d PERFORMANCE` reports thermal and power throttling. A throttled card shows up as tokens/s drifting down over hours, so log tokens/s for the whole run (Chapter 9.3). Make sure the power supply has headroom and that the room can shed the heat: a 400 W card running for a week is 67 kWh.

> **Reference machine.** 410 W of 420 W and 76°C under the current job, fan at 72%, no throttling. Normal.

### Exercises

1. Fill in the inventory table for your machine, including free space on every disk.
2. Measure peak memory at three micro-batch sizes for a 100M-parameter model and fit the line. Predict the largest micro-batch that fits, then check it.
3. Compute how many days of a 400 W accelerator equal the cost of renting one H100 for the same number of FLOPs at your electricity price and the rental price in Chapter 13.2.
