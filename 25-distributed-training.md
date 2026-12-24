# 25 · Distributed training that survives interruption

Throughput is useful only if every rank contributes the intended examples to the intended update. Start with a one-step correctness proof. Add faster communication after that proof passes.

## 25.1 Draw the device mesh

Suppose 64 GPUs are factored into four data replicas, four tensor shards, two pipeline stages and two context shards. Each replica consumes a distinct batch. The other 16 devices cooperate on that batch. With micro-batch two sequences, length 8,192 and accumulation eight, the global update contains 4 × 2 × 8,192 × 8 = 524,288 positions before masking. Multiplying by all 64 devices would overcount by 16.

| Axis | Split | Critical traffic |
|---|---|---|
| Data | Examples | Gradient reduction or sharded state collectives |
| Tensor | Dimensions inside a block | Activation reductions and gathers |
| Pipeline | Consecutive layers | Activations forward, gradients backward |
| Context | Sequence positions | KV exchange or attention reductions |
| Expert | Routed feed-forward weights | Variable token dispatch and return |

Expert groups can reuse ranks from other axes. Specify the group membership matrix instead of multiplying every named degree. Put frequent latency-sensitive collectives on the fastest links. Benchmark the exact message sizes. A ring all-reduce over P ranks sends approximately 2(P−1)/P times the payload per rank. A 2 GB payload on eight ranks therefore sends about 3.5 GB per rank. Dividing by measured link throughput gives a lower bound before contention and synchronization.

For a simple balanced fill-and-drain pipeline with s stages and m micro-batches, the idealized bubble fraction is (s−1)/(m+s−1). With four stages and eight micro-batches that is 27%. Doubling m reduces the bubble but may change the global batch or shrink kernels. Profile imbalance before adding stages.

## 25.2 Size the largest live allocation

A 7B model with FP32 parameters, FP32 gradients and two FP32 Adam moments needs about 112 GB for those tensors. Ideal eight-way full sharding leaves 14 GB per rank. Add the largest simultaneously gathered blocks, collective buffers, optimizer temporaries, saved activations, logits, allocator slack and checkpoint staging. Tied input and output can complicate stage placement. Check both first-step and steady-state peaks.

For models larger than a single device, construct on meta, shard, materialize and initialize or restore distributed tensors. Verify parameter tying and identical initial global values against a small unsharded model. Initialize the optimizer after wrapping. Empty allocated memory contains no usable weights. Confirm the first forward against the oracle before launching the full cluster.

## 25.3 Average by valid targets

Rank A has one valid token with loss 4. Rank B has nine with mean 1. Averaging local means gives 2.5. The desired value is (4+9)/10 = 1.3. With gradient averaging over P replicas, backpropagate P times each local loss sum divided by the global valid count. Include all accumulation micro-batches in that denominator. A rank with zero labels still joins collectives with a graph-connected zero. If the global count is zero, skip the step on every rank together.

[distributed.py](code/distributed.py) compares each DDP update against a serial oracle. Its eight examples per step include uneven masks. [checks.py](code/checks.py) also simulates the arithmetic and tests sampler wrap with one, two and four ranks on CPU.

## 25.4 Commit and recover

Treat the global sample cursor as the primary progress record. Save the data manifest, topology, schedule in consumed tokens, optimizer moments, random streams and any precision state. Avoid duplicating samples when rank counts change by slicing each global batch after choosing its indices.

For a sharded save give each attempt a unique prefix. Freeze a consistent snapshot before asynchronous writes. Wait for every rank's completion, validate shard sizes and hashes and publish a completion manifest last. Restore only complete generations. A single local file can use same-filesystem rename. Multiple object-store keys require a separate commit protocol. Keep the previous good generation until a restore test passes.

The toy job saves replicated state from rank zero. In a fresh disposable directory run the first command expecting a deliberate nonzero exit. It kills the writer after creating a pending file on the second step. The second command reloads the first committed update with a different rank count.

```bash
scratch=$(mktemp -d)
python -m torch.distributed.run --standalone --nproc-per-node=2 code/distributed.py "$scratch" --interrupt
python -m torch.distributed.run --standalone --nproc-per-node=1 code/distributed.py "$scratch"
```

Use [recovery.py](code/recovery.py) where local sockets are unavailable. It simulates two ranks, truncates the pending file and resumes with one. This covers the cursor, numerical reduction and file protocol. Real collective failure, NCCL, sharded restoration and scheduler replacement still require a cluster test.

## 25.5 Decide whether to scale

Measure step-time percentiles by rank, data queue depth, all-gather wait, communication overlap, host stalls, network retransmissions and checkpoint bandwidth. Compare useful tokens per billed second including restarts. With checkpoints every I seconds and independent uniformly timed faults, expected lost work per fault is about I/2. For blocking save time S and mean time between interruptions M, a rough overhead is S/I + I/(2M). Minimizing gives I ≈ √(2SM). Recalculate after measuring asynchronous contention.

**Exercise.** Compare two mesh layouts at the same global valid tokens. Draw their largest simultaneous allocation and network transfers. Interrupt a pending save, replay the first resumed batch and compare its IDs and parameter update against the unbroken job. Record exact sample identity separately from floating-point tolerance.
