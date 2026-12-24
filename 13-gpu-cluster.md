## Chapter 13 — Pre-training on a rented NVIDIA cluster

One rented 8×H100 node does in an evening what the RTX 3090 does in six weeks: about 3.2 PFLOP/s sustained, for roughly $22 an hour. A week on one node buys a compute-optimal dense model of about 4B parameters on 80B tokens for under $4,000. Eight nodes for two weeks buys about 16B on 320B tokens for about $60,000. Past a few billion parameters, data, failures and engineering time become the limits, not money.

**Planning scenario, December 2026.** Prices and throughput are illustrative assumptions. Recalculate with a dated provider quote and the measured throughput of a representative job. The H100 estimate assumes roughly 40% MFU.

### 13.1 What you rent

| | H100 SXM (80 GB) | B200 (\~180 GB usable) | RTX 3090 (reference) |
| --- | --- | --- | --- |
| bf16 dense tensor peak | 989 TFLOP/s | \~2,250 TFLOP/s | \~71 TFLOP/s |
| FP8 dense peak | 1,979 TFLOP/s | \~4,500 TFLOP/s | — |
| Memory, bandwidth | 80 GB HBM3, 3.35 TB/s | \~180 GB HBM3e, \~8 TB/s | 24 GiB, 0.94 TB/s |
| Planning throughput (about 38–40% MFU, bf16 for rented GPUs) | \~400 TFLOP/s | \~850 TFLOP/s | 30 TFLOP/s (measured) |
| Typical on-demand price (neoclouds) | $2.50–3.20 / GPU-hour | $5–9 / GPU-hour | owned |
| Hyperscaler on-demand | \~$7 / GPU-hour | \~$14 / GPU-hour | |
| FLOPs per dollar at $2.75 and $6.50 per GPU-hour | \~5.2 × 10¹⁷ | \~4.7 × 10¹⁷ | |

Two consequences. First, H100 and B200 cost about the same per useful FLOP, so pick by availability and memory, not by price. B200’s larger memory matters for big MoE models and long context. Second, hyperscaler on-demand pricing is 2–3× the neoclouds’. Use it only if your data or credits already live there.

The unit you rent is a **node**: 8 GPUs joined by NVLink/NVSwitch (hundreds of GB/s between any two GPUs in the box), local NVMe, and for multi-node jobs, an InfiniBand or RoCE fabric (typically 400 Gb/s per GPU). Ask for the fabric explicitly: a cluster sold without it is eight separate machines, not one.

### 13.2 Planning: what compute buys

Use \~$1.90 per 10¹⁸ FLOPs (H100 at $2.75/GPU-hour and 400 TFLOP/s). Compute-optimal, dense, 20 tokens per parameter:

| Budget | Compute (FLOPs) | Compute-optimal model | Tokens | Wall-clock on one 8×H100 node |
| --- | --- | --- | --- | --- |
| $250 | 1.3 × 10²⁰ | 1.0B | 21B | 11 hours |
| $1,000 | 5.2 × 10²⁰ | 2.1B | 42B | 2 days |
| $5,000 | 2.6 × 10²¹ | 4.7B | 93B | 9.5 days |
| $25,000 | 1.3 × 10²² | 10B | 210B | 47 days (use 4–8 nodes) |
| $100,000 | 5.2 × 10²² | 21B | 420B | 190 days (use 16–32 nodes) |

Add 30–50% on top for proxy sweeps, smoke tests, restarts after failures, evaluation and idle time between jobs. A first rental usually needs the full 50%.

Some reference runs, and the same work on the local machines:

| Run | Compute (FLOPs) | One 8×H100 node | Cost | Mac Studio (est.) | RTX 3090 |
| --- | --- | --- | --- | --- | --- |
| 337M on 6.2B tokens | 1.3 × 10¹⁹ | 1.1 hours | \~$25 | 3 days | 4.9 days (measured) |
| 1B on 20B tokens (compute-optimal) | 1.2 × 10²⁰ | 10 hours | \~$230 | 31 days | 46 days |
| 1B on 100B tokens (over-trained, Chapter 6.5) | 6.0 × 10²⁰ | 2.2 days | \~$1,150 | 5 months | 7.7 months |
| 3B on 60B tokens | 1.1 × 10²¹ | 3.9 days | \~$2,100 | 9 months | — |
| 7B on 140B tokens | 5.9 × 10²¹ | 21 days (or 2.7 days on 8 nodes) | \~$11,000 | — | — |

The step change is between rows two and three. A 1B model is a weekend experiment on rented hardware, so you can afford several runs: ablations at full scale, not just at proxy scale.

### 13.3 Single node first

Stay on one node until the run genuinely needs more. Inside a node, profile NVSwitch traffic alongside compute. Across nodes, every gradient all-reduce crosses the fabric, and every failure mode multiplies. One node covers compute-optimal dense models up to about 4B in a week, and over-trained 1–3B models in days.

Go multi-node when either the model needs more than a week on one node, or the model’s training state no longer fits in 8 × 80 GB with sharding (about 25–30B dense parameters at 16 bytes each, leaving room for activations).

### 13.4 First hour of every rental

GPUs in rented clusters fail, and some arrive already degraded. Before spending money on training, spend an hour checking the hardware:

1. **Inventory.** `nvidia-smi` shows 8 GPUs, the expected memory, no ECC errors, and the expected power limit. `nvidia-smi topo -m` shows NVLink between every pair.
2. **Diagnostics.** Run the provider’s burn-in, or `dcgmi diag -r 3` where DCGM is installed.
3. **Matmul peak, per GPU.** The `check_gpu.py` test from Chapter 2. A GPU far below its siblings is throttled or faulty: ask for a replacement now, not on day 3.
4. **Collective bandwidth.** NCCL’s `all_reduce_perf` from `nccl-tests`, within the node and then across nodes. Compare against the provider’s published figure; a node well below the others will slow every step of the job.
5. **Smoke run.** 30 updates of the real config, with a save and a resume (Chapter 9.1). Record tokens/s and MFU, and replace the planning figures in this chapter with them.

### 13.5 The software

The single-GPU loop of Chapter 7 carries over. Four things change: a launcher, a parallelism wrapper, per-rank data, and sharded checkpoints.

**Launch** one process per GPU with `torchrun`. On one node:

```bash
torchrun --standalone --nproc_per_node 8 train.py --config run.json
```

On several nodes, start the same command on each with `--nnodes N --rdzv_backend c10d --rdzv_endpoint <head-node>:29500`, or let the cluster’s scheduler (usually Slurm, through `srun`) do it.

**Wrap the model.** The following is integration pseudocode. Chapter 25 has a runnable DDP job. Below about 3B dense parameters, the full AdamW state fits on one 80 GB GPU, and DDP (Chapter 8.4) is simplest and fastest. Above that, shard parameters, gradients and optimizer state across GPUs with FSDP2:

```python
import os, torch, torch.distributed as dist
from torch.distributed.fsdp import fully_shard

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

with torch.device("meta"):
    model = GPT(cfg)
for block in model.blocks:      # shard block by block, then the rest
    fully_shard(block)
fully_shard(model)
model.to_empty(device=torch.device("cuda", torch.cuda.current_device()))
# Project-specific initialization or distributed load is mandatory here.
# Check tying, initialize every norm and projection, then create the optimizer.
initialize_or_load_shards(model, cfg)
model = torch.compile(model)
```

**Give each rank its own data.** Keep one global, seeded window order, as in Chapter 7.1, so the run is reproducible and resumable at any world size. At update n, take the global batch `order[n*G:(n+1)*G]` and let rank r read every `world`-th window of it, starting at r.

**Checkpoint sharded and often.** Use `torch.distributed.checkpoint` (DCP): every rank writes its own shard in parallel, and the checkpoint can be reloaded at a different world size. Write to shared storage every 30–60 minutes of wall-clock, not every N updates; at these prices an hour of lost work is real money. Save asynchronously (`dcp.async_save`) so training doesn’t stall while the files are written. Copy milestones to object storage off the cluster: when the rental ends, its disks go too.

**Throughput.** In the order to try them, after `torch.compile` and bf16:

1. **Micro-batch.** Use the largest that fits, with 80 or 180 GB per GPU, and reduce gradient accumulation to match.
2. **Attention kernel.** `scaled_dot_product_attention` can dispatch to a fused kernel. FlashAttention-3 on H100, or the current Blackwell kernels on B200, are faster again for long context.
3. **Overlap communication.** FSDP2 prefetches the next block’s parameters while computing the current one; check that the profiler shows compute and NCCL kernels overlapping.
4. **FP8 matmuls** (`torchao` float8 training, or Transformer Engine). Typically 1.2–1.5× on H100 and B200 for models above \~1B. FP8 does change numerics: ablate it on a proxy run against bf16 before using it for a long run.

40% MFU on H100 is a good first target; 50% or more is possible on large dense models with all of the above.

### 13.6 Batch size and learning rate at scale

With 8–64 GPUs, the global batch is no longer free to choose. Each GPU wants a large micro-batch, so the minimum batch is micro-batch × context × independent data replicas. Eight H100s at 16 × 2,048 each is 262K tokens per step, before any accumulation.

- Target a global batch of about 0.5–1M tokens for 1B models and 1–4M for 7B and up, provided this stays below the critical batch size (Chapter 7.5).
- Re-sweep the learning rate at the batch size you will actually use. Larger batches tolerate higher LR, roughly as its square root, but measure it on a proxy rather than scaling a single-GPU value.
- A longer warm-up (1–2K updates) is cheap insurance at high LR and large batch.

### 13.7 Architectures at cluster scale

The cluster is where an architecture’s systems cost appears. A design that trains well at 100M on one GPU can lose half its throughput across 64, if its communication pattern fights the hardware.

| Architecture family | Parallelism it needs | What to watch |
| --- | --- | --- |
| Dense transformer | DDP, then FSDP; tensor parallel only above \~30B | The best-supported case; every kernel exists |
| Mixture-of-experts | Expert parallelism: experts sharded across GPUs, tokens exchanged by all-to-all | All-to-all crosses the fabric every layer: keep expert groups within a node where possible. Load balance (auxiliary loss or bias-based routing) decides whether GPUs sit idle. Memory scales with total parameters, compute with active, so B200’s memory pays here |
| Long context (32K+) | Context (sequence) parallelism, such as ring attention, once one GPU can’t hold the activations | Attention FLOPs grow as T²: count them in MFU, or long-context runs look falsely inefficient |
| State-space and linear-attention hybrids | Same as dense | Speed depends on fused scan kernels (mostly written in Triton or CUDA). Check that the kernel exists and is fast on your GPU generation before renting time for it |
| Novel layers | Whatever their structure allows | Profile one node first. A custom op without a fused kernel can bottleneck every GPU at once |

The general rule: **prove a new architecture at small scale locally (Chapters 6.6, 12), confirm its throughput on one rented node, and only then buy multi-node time for it.** A scaling-law curve fitted on cheap hardware tells you what loss to expect; the single-node benchmark tells you what it will cost.

### 13.8 Data at cluster scale

Compute stops being scarce long before data does. A compute-optimal 4B model needs 80B tokens, and an over-trained 1B model 100B or more. Few single-domain corpora come close, and the value of repetition needs measurement (Chapter 3.6).

- **Base the mix on large open corpora.** Filtered web text (FineWeb, FineWeb-Edu, DCLM), code and reference text supply hundreds of billions to trillions of tokens. Put specialist data in the mix at a fixed share, then upweight it in the anneal (Chapter 11.1).
- **Tokenize before you rent GPUs.** Tokenizing 100B tokens on a 6-core workstation takes days. Use rented CPU instances in the same region, or download corpora already tokenized with your tokenizer. Never pay for GPUs to wait on tokenization.
- **Stage data next to the GPUs.** 100B tokens is 200 GB at `uint16` (vocabularies up to 65,536) and 400 GB at `uint32`. Copy it to each node’s local NVMe before the run, and verify the SHA-256s against the manifest on every node. Uploads from a home connection take days at this size; egress charges apply when you move data out of a cloud.
- **Licences.** A model trained at this scale is likely to be shared. Check that every source’s licence permits what you plan to do with the model (Chapter 3.1).

### 13.9 Operating a rented run

- **Expect failures.** At tens to hundreds of GPUs, a GPU or node fault every few days is normal. Large published runs report interruptions daily. Automate restart from the last checkpoint, as Chapter 9.2 does for one GPU, and keep a spare node in reserve for long multi-node jobs if the provider allows it.
- **Watch the money.** Idle GPUs bill at the same rate as busy ones. Shut down nodes between jobs, and set a billing alert.
- **Spot and preemptible capacity** costs 30–60% less, but can be reclaimed within minutes. It suits sweeps and ablations, given frequent checkpoints; it rarely suits a long multi-node run.
- **Reserved capacity** (weekly or monthly commitments) is the cheapest per hour for a known long run. Commit only after one on-demand week has proved the code, the throughput and the provider.
- **Keep the journal** (Chapter 9.6), with the node IDs. A hardware fault that recurs is usually the same node.

### 13.10 Pre-rental checklist

- [ ] Architecture proven at small scale: a scaling curve on local hardware
- [ ] Code runs on 2 GPUs locally or on a 1-GPU rental: DDP/FSDP, per-rank data, sharded save and resume
- [ ] Tokenized data staged in the cloud region, with a manifest of SHA-256s
- [ ] LR and batch chosen from a proxy sweep at the target global batch
- [ ] Checkpoints every 30–60 minutes to shared storage; milestones to object storage
- [ ] Automatic restart; billing alert; shut-down plan for when the run ends
- [ ] First-hour hardware checks scripted (13.4)

### Exercises

1. Price a compute-optimal 1B and a 7B dense run at three rental prices, including a 15% allowance for restarts and evaluation.
2. On one rented node, script the first-hour checks (13.4) and record the all-reduce bandwidth and the matmul and training throughput.
3. Wrap the reference implementation in FSDP2 (13.5) and confirm that 200 updates on 8 GPUs match a single-GPU run at the same global batch to within float noise.

**Advanced lab** · [25 · Distributed training that survives interruption](25-distributed-training.md)
