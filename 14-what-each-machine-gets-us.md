## Chapter 14 — What each machine gets us

These are December 2026 planning scenarios using the assumptions in Chapters 12 and 13. Only the RTX 3090 has local measurements. The RTX 3090 is for fast, cheap experiments up to a few hundred million parameters. The Mac Studio is for anything that needs memory more than compute: sparse and long-context models, and post-training of large open models. A rented cluster is for the final pre-training runs of 1B parameters and up. Used together, they form one research pipeline: invent locally, prove locally, scale in the rented cluster.

### 14.1 Side by side

| | RTX 3090 (reference machine) | Mac Studio, M5 Ultra, 512 GB | One 8×H100 node, rented | 8 nodes (64×H100), rented |
| --- | --- | --- | --- | --- |
| Sustained training throughput | 30 TFLOP/s (measured) | \~45 TFLOP/s (estimate, Ch. 12.3) | \~3.2 PFLOP/s | \~25 PFLOP/s |
| Memory for training state | 24 GiB | \~460 GiB usable | 640 GB (8 × 80) | 5.1 TB |
| Largest dense model trainable with AdamW | \~1B, with every trick in Ch. 8.3 | \~20B | \~25–30B with FSDP | \~200B with FSDP + tensor parallel |
| Compute in one week | 1.8 × 10¹⁹ | 2.7 × 10¹⁹ | 1.9 × 10²¹ | 1.5 × 10²² |
| Compute-optimal dense model in a week | 390M on 7.8B tokens | 480M on 9.5B | 4B on 80B | 11B on 230B |
| Cost of one week | Power only | Power only, after $22,299 | \~$3,700 | \~$30,000 |
| Cost of a 1B, 20B-token run | 46 days of the machine | 31 days | 10 hours, \~$230 | \~1.5 hours, \~$230 + overhead |
| Software | PyTorch + CUDA: broad kernel support | MLX (or PyTorch MPS): fewer fused kernels | PyTorch + CUDA, NCCL | Same, plus a scheduler and fabric |

Read the compute rows in ratios. The Mac is 1.5× the 3090. One rented node is 70× the Mac. Eight nodes are 8× one node. The memory rows tell a different story: the Mac holds 20× what the 3090 holds, and it is not far behind a whole H100 node.

### 14.2 The kinds of models each tier produces

**RTX 3090: proxies and small specialists.**

- Dense models up to \~400M parameters, compute-optimal, in a week; 125M in under a day.
- Scaling-law sweeps (Chapter 6.6): five models from 10M to 150M in a day and a half. This is the most valuable thing this tier does: it tells you what a big run should achieve before you pay for it.
- Architecture ablations at 10–150M: a new attention variant, a new normalization, a new optimizer, compared at equal FLOPs.
- Post-training (SFT, DPO) of models up to \~1B.
- Not suited to: MoE beyond toy sizes, long context beyond \~8K, anything above 1B.

**Mac Studio: memory-bound models and large post-training.**

- Dense models up to \~500M in a week, \~1B in a month: the same ceiling as the 3090, reached 1.5× sooner and without activation checkpointing.
- **Mixture-of-experts** where total parameters exceed what a GPU card holds. An MoE with 1B active and 8B total parameters trains at the cost of a 1B dense model, and its \~120 GiB of state fits here with room to spare. No other local option can do this.
- **Long-context models** trained at 16–64K from the start, at a few hundred million parameters, to study length generalization and long-range memory directly.
- **Recurrent, state-space and hybrid architectures** with large per-layer state, at small scale, written in plain MLX or as Metal kernels. Expect lower MFU than on CUDA until the kernels exist.
- Continued pre-training of open 1–8B models on a new domain or language (8B on 1B tokens in about 12 days).
- Full fine-tuning of 8–14B models; LoRA on 70B and larger; DPO on 8B.
- Serving very large open models (100B+) as judges, teachers for distillation or generators of synthetic training data.
- Not suited to: compute-optimal pre-training above \~1B. It would take months, and a rental does the same work for a few hundred dollars.

**One rented 8×H100 node: real pre-training runs.**

- Compute-optimal dense models from 1B (an evening) to 4B (a week).
- Over-trained small models for deployment, such as 1B on 100B tokens in two days (\~$1,150). These are the best models per inference FLOP (Chapter 6.5).
- Full-scale confirmation of an architecture proven at proxy scale. Train it and the dense baseline at matched compute at 1B, where the scaling curve predicts the gap.
- MoE up to tens of billions of total parameters, with expert parallelism inside the node.
- Not suited to: models whose compute-optimal run takes more than a few weeks, above \~5B.

**Multi-node rented clusters: foundation-scale base models.**

- Dense models of 7–20B on 140–420B tokens, for $11,000–100,000 of compute.
- Large MoE models whose total parameters exceed one node’s memory.
- Long-context pre-training with context parallelism.
- What this tier requires beyond money: hundreds of billions of tokens of good data (Chapter 13.8), sharded checkpoints and automatic restart (13.9), and engineering time. These, not GPU-hours, are usually the binding limits.

### 14.3 The limits, tier by tier

| Tier | Binding limit | What relaxes it |
| --- | --- | --- |
| RTX 3090 | Compute, then memory at \~1B | Rent (Chapter 13) |
| Mac Studio | Compute; kernel coverage for novel architectures | Rent for pre-training; write Metal kernels for new ops |
| One node | Wall-clock above \~5B; data above \~100B tokens | More nodes; larger open corpora |
| Multi-node | Data, reliability, engineering time | Better data pipelines, automation, people |

A 5B-token source at four exposures yields 20B tokens. Whether that supports a useful 1B model depends on the cost of repetition and the target tasks. Compare against a broader mix.

### 14.4 Buy or rent

The Mac’s price, $22,299, rents about 8,100 H100-hours: 1.2 × 10²² FLOPs at 40% MFU. Running nonstop for three years at 45 TFLOP/s, the Mac delivers about 4.3 × 10²¹ FLOPs, roughly a third of that. **For pre-training throughput alone, this scenario favors rental over three years.** It would take roughly eight years to match the assumed rental compute, ignoring changes in prices and electricity costs.

So buy the Mac for what rental doesn’t give you cheaply. It has 512 GB that is always available, and no meter running while you think, debug and iterate. It also serves large models locally, and keeps all your data on your own machine. For pre-training at 1B and above, rent.

### 14.5 One pipeline across the three tiers

For any new model, and especially a new architecture:

1. **Prototype at 10–50M on the 3090 or the Mac.** Make it train stably and check that initial loss is ln V (Chapter 5.5). Get a parity check against a known dense baseline on the same data.
2. **Fit a scaling curve locally.** Five sizes from 10M to 150M (300M on the Mac), each compute-optimal, for both the new design and the baseline (Chapter 6.6). Compare the two curves at equal FLOPs. If the new design doesn’t beat the baseline by more than the noise at the larger sizes, it won’t at scale either.
3. **Port and benchmark on one rented node for an hour.** Measure MFU. A design that wins on loss per FLOP but runs at half the baseline’s MFU wins only if its loss gain is worth twice the compute.
4. **Run at 1B on one node,** new design against baseline, matched compute. Check that both land on their predicted curves. A point well off the curve is a bug (Chapter 6.6).
5. **Scale to the target size** on as many nodes as the budget allows, with the pre-rental checklist (Chapter 13.10).
6. **Post-train on the Mac** (Chapter 11), and serve and evaluate there.

Each step costs about 10× the one before. Its job is to kill bad ideas at the price of the previous step.

### Exercises

1. For a model you want to build, choose a tier using 14.1 and 14.3 and write the case in numbers: FLOPs, memory, days and dollars.
2. Take one architecture idea through steps 1–3 of the pipeline in 14.5 and decide, from the fitted curves, whether it earns step 4.
