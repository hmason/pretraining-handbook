## Chapter 12 — Pre-training on a Mac Studio (M5 Ultra, 512 GB)

A Mac Studio with an M5 Ultra and 512 GB of unified memory should sustain about 45 TFLOP/s of training work: roughly 1.5× this 3090. That buys a compute-optimal model of about 480M parameters in a week, or about 1B in a month. Its real advantage is not speed but memory: 512 GB holds models twenty times larger than a 24 GiB card can. That matters most for architectures whose memory grows faster than their compute (mixture-of-experts, long context, wide recurrent state), and for continued pre-training and fine-tuning of large open models.

**Planning scenario, December 2026.** The following hardware, software and price assumptions are inputs to a sizing exercise. We have no local measurements on this configuration. Verify availability, memory, kernel support and pricing before using the estimates. Section 12.3 replaces assumed rates with measurements.

### 12.1 The machine

| Component | Mac Studio, M5 Ultra | What it limits | Compare: this 3090 |
| --- | --- | --- | --- |
| Chip | M5 Ultra: two M5 Max dies fused, 36-core CPU, 80-core GPU with Neural Accelerators in each core | Throughput | GA102, 82 SMs |
| Memory | 512 GB unified LPDDR5X, shared by CPU and GPU | Model size, micro-batch, context | 24 GiB GDDR6X + 61 GiB system RAM |
| Memory bandwidth | 1.2 TB/s | Elementwise ops, optimizer step, inference decode | 936 GB/s |
| 16-bit matmul peak (estimate) | \~120 TFLOP/s: MLX reaches \~59 TFLOP/s on one M5 Max, ×2 | Upper bound on speed | \~71 TFLOP/s |
| fp32 matmul | Several times slower than bf16 | Use FP32 as a numerical reference | |
| GPU power under MLX load | \~155–180 W (reported) | Check sustained temperatures and power | 410 W |
| Interconnect to other Macs | Thunderbolt 5, with RDMA support in MLX | Multi-Mac data parallel (12.8) | PCIe |
| Price, 512 GB configuration | $22,299 (512 GB requires the 80-core GPU) | | |

A prompt-processing benchmark cannot establish training throughput. Measure forward, backward, optimizer and data movement on the actual model. Compare against the same recipe on CUDA.

### 12.2 Planning throughput

Training is mostly matmuls, but norms, activations, the optimizer step and attention softmax run at memory speed. On the 3090, sustained work was 42% of peak. Assuming the M5 Ultra lands at about 35–40% of its estimated 120 TFLOP/s gives the planning figure:

```latex
S_{\text{Mac}} \approx 45\ \text{TFLOP/s} \quad (\text{vs. } 30\ \text{on this 3090})
```

At that rate a 337M dense transformer would run at about 6 × 3.37 × 10⁸ ÷ 4.5 × 10¹³ ≈ **22,000 tokens/s**, against 14,751 measured on the 3090. A 6.2B-token run would take 3.2 days instead of 4.9.

Two things could make the real number worse: the two dies of an Ultra may not scale perfectly on one training job, and MLX’s fused kernels for training are younger than CUDA’s. One could make it better: micro-batches are no longer limited by 24 GiB, and larger matmuls run closer to peak.

### 12.3 First-day benchmark

Replace the estimates in this chapter with three measurements, all on an idle machine:

1. **Matmul peak.** Time a bf16 8,192³ matmul in MLX, as `check_gpu.py` does in PyTorch. Expect \~100–120 TFLOP/s if the Ultra scales. Use the measured figure as the peak in every MFU calculation, since Apple publishes none.
2. **Training throughput.** Run 30 updates of a 337M dense shape (24 × 1,024) at micro-batch 32 × 1,024 with the loop in 12.6. Skip the first few updates, which include compilation. Compute 6N × tokens/s and divide by the matmul peak to get MFU.
3. **Parity.** Train a small model (100–150M) for 2,000 updates on the Mac and on a CUDA machine, with the same seed, data order and LR. The two validation-loss curves should agree to within about 0.01 nats. If they don’t, the port has a bug: tokenizer, data window, initialization or schedule. Find it before any long run.

Then put the measured tokens/s into the tables in 12.4 and Chapter 14. Repeat steps 2–3 for each new architecture before trusting it here: a design that relies on an operation MLX runs slowly will show a much lower MFU than the dense baseline (12.7).

### 12.4 What fits: compute

For a dense model at 45 TFLOP/s and 20 tokens per parameter (Chapter 6). For mixture-of-experts, read N as *active* parameters (12.7):

| Wall-clock | Compute (FLOPs) | Compute-optimal model | Tokens |
| --- | --- | --- | --- |
| 1 day | 3.9 × 10¹⁸ | 180M | 3.6B |
| 1 week | 2.7 × 10¹⁹ | 480M | 9.5B |
| 30 days | 1.2 × 10²⁰ | 990M | 20B |
| 90 days | 3.5 × 10²⁰ | 1.7B | 34B |

| Model | Tokens | RTX 3090 (measured rate) | Mac Studio (estimate) |
| --- | --- | --- | --- |
| 125M | 2.5B | 17 hours | 12 hours |
| 337M | 6.7B | 5.2 days | 3.5 days |
| 760M | 15B | 26 days + checkpointing | 18 days, no checkpointing needed |
| 1B | 20B | 46 days + checkpointing | 31 days |
| 1.3B | 26B | 78 days + checkpointing | 52 days |

For dense models the ceiling for pre-training from scratch is about 1B parameters, the same as on the 3090, and for the same reason: compute runs out first. What changes is that 760M–1B models no longer need activation checkpointing or tiny micro-batches, so they lose none of their 30%.

Check the data side too: a 1B model at 20 tokens per parameter needs 20B tokens. A single-domain corpus of a few billion tokens supports that only with 3–4 passes, an exposure count to test in Chapter 3.6.

### 12.5 What fits: memory

With AdamW, each parameter needs 16 bytes of persistent state (Chapter 1). By default macOS lets the GPU wire only part of unified memory. Raise the limit for long jobs, leaving the OS 32–48 GB:

```bash
sudo sysctl iogpu.wired_limit_mb=471000   # ~460 GiB for the GPU; resets at reboot
```

| Model | Persistent AdamW state | Fits for full training? |
| --- | --- | --- |
| 1B | 15 GiB | Yes, at large micro-batch and 8–32K context |
| 3B | 45 GiB | Yes, easily |
| 7–8B | 104–119 GiB | Yes |
| 14B | 209 GiB | Yes, with moderate micro-batch |
| 20B | 298 GiB | Yes, with activation checkpointing |
| 30B | 447 GiB | No: no room for activations |

For dense models, memory is no longer the constraint on anything you could afford to *pre-train* here. Architectures that spend memory without spending compute are another matter (12.7), and so is everything in 12.9.

### 12.6 The software: MLX

Use MLX, Apple’s array framework, for long runs. PyTorch’s MPS backend runs most PyTorch training code once the device is `"mps"`, and it is the quickest way to try existing code. But `torch.compile` support on MPS is immature and fused attention and optimizer kernels are fewer. Benchmark both in 12.3, and expect MLX to win.

```bash
python3 -m venv ~/llm
~/llm/bin/pip install mlx numpy tokenizers   # macOS 26.2+, Apple silicon
```

Everything up to the token stream is framework-independent. Token streams, manifests and tokenizers built on any machine (Chapters 3–4) copy over unchanged: re-verify their SHA-256s against the manifest after copying. Preflight checks (Chapter 9.1) port directly, because they only read files and count parameters.

The Chapter 5 block in MLX is nearly line for line the same. Treat it as the template for porting any architecture: replace the attention or MLP sub-layer, keep the residual and normalization scaffolding. MLX has no autocast, so keep parameters in fp32 and cast to bf16 inside each matmul. The fp32 master weights then receive the updates, as in PyTorch mixed precision:

```python
import mlx.core as mx, mlx.nn as nn

class Linear16(nn.Linear):            # fp32 weights, bf16 matmul
    def __call__(self, x):
        return x.astype(mx.bfloat16) @ self.weight.astype(mx.bfloat16).T

class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.h, self.hd = n_head, d // n_head
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = Linear16(d, 3 * d, bias=False)
        self.proj = Linear16(d, d, bias=False)
        self.qn, self.kn = nn.RMSNorm(self.hd), nn.RMSNorm(self.hd)  # QK-norm
        self.rope = nn.RoPE(self.hd, base=10000.0)
        hidden = 256 * ((8 * d // 3 + 255) // 256)
        self.gate_up = Linear16(d, 2 * hidden, bias=False)
        self.down = Linear16(hidden, d, bias=False)

    def __call__(self, x):
        B, T, C = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, T, 3, self.h, self.hd).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                      # (B, H, T, hd)
        q, k = self.rope(self.qn(q)), self.rope(self.kn(k))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5, mask="causal")
        x = x + self.proj(y.transpose(0, 2, 1, 3).reshape(B, T, C))
        g, u = mx.split(self.gate_up(self.n2(x)), 2, axis=-1)
        return x + self.down(nn.silu(g) * u)

class GPT(nn.Module):
    def __init__(self, V, L, d, n_head):
        super().__init__()
        self.wte = nn.Embedding(V, d)
        self.blocks = [Block(d, n_head) for _ in range(L)]
        self.norm = nn.RMSNorm(d)

    def __call__(self, idx):
        x = self.wte(idx)
        for b in self.blocks:
            x = b(x)
        return self.wte.as_linear(self.norm(x))               # tied output head
```

Initialize as in Chapter 5.5 (std 0.02, residual projections scaled by 1/√(2L)) and check that the initial loss is near ln V = 10.40.

The loop, from Chapter 7. Unified memory means there is no host-to-device copy, and the example assumes a 32 × 1,024 micro-batch. Confirm peak memory before adopting it.

```python
import numpy as np, mlx.optimizers as optim
from functools import partial

model = GPT(32768, 24, 1024, 16)
warm, total, B, T = 100, 190_000, 32, 1024
lr = optim.join_schedules(
    [optim.linear_schedule(0.0, 3e-4, warm), optim.cosine_decay(3e-4, total - warm, 3e-5)], [warm])
opt = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], weight_decay=0.1)

def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x).astype(mx.float32), y, reduction="mean")

grad_fn = nn.value_and_grad(model, loss_fn)
state = [model.state, opt.state]

@partial(mx.compile, inputs=state, outputs=state)
def step(x, y):
    loss, grads = grad_fn(model, x, y)
    grads, gnorm = optim.clip_grad_norm(grads, 1.0)
    opt.update(model, grads)
    return loss, gnorm

train = np.memmap("train.bin", dtype="<u2", mode="r")
order = np.arange((len(train) - 1) // T) * T
np.random.default_rng(1337).shuffle(order)               # same order as the PyTorch loop

for n in range(start, total):
    w = np.stack([train[s:s + T + 1] for s in order[n * B:(n + 1) * B]]).astype(np.int32)
    loss, gnorm = step(mx.array(w[:, :-1]), mx.array(w[:, 1:]))
    mx.eval(state, loss, gnorm)                           # MLX is lazy: force the step
```

Three differences from the PyTorch loop in Chapter 7 to handle:

- **Weight decay groups.** MLX’s `AdamW` decays every parameter. To exempt norms and biases (Chapter 7.2), apply decay yourself to 2-D weights only, or accept the small difference and confirm it in the parity test.
- **Laziness.** Nothing runs until `mx.eval`. Evaluate the state every step, or the graph grows without bound.
- **Checkpoints.** Save weights and optimizer state as safetensors, to a temporary name and then `os.replace`, exactly as in Chapter 7.7:

```python
from mlx.utils import tree_flatten
model.save_weights(f"{out}/model.tmp.safetensors")
mx.save_safetensors(f"{out}/opt.tmp.safetensors", dict(tree_flatten(opt.state)))
```

Keep a converter that maps MLX parameter names to the PyTorch model’s, so a checkpoint from either framework can be evaluated with the same tools, including `lm-evaluation-harness`.

### 12.7 Architectures on Apple silicon

Unified memory changes which architectures are cheap to try. A design is easy here when it is built from matmuls, elementwise ops and standard attention, and harder when its speed depends on a hand-written CUDA kernel.

| Architecture family | Compute scales with | Memory scales with | On this Mac |
| --- | --- | --- | --- |
| Dense transformer (Chapter 5) | Total parameters | Total parameters | Baseline: everything in this chapter |
| Mixture-of-experts (MoE) | *Active* parameters per token | *Total* parameters | The best fit for this machine. An MoE with 8B total and 1B active parameters needs \~120 GiB of optimizer state but only the compute of a 1B dense model. MLX’s gather matmuls (as in `mlx-lm`’s MoE layers) route tokens to experts without padding |
| Long-context attention (8–128K) | Parameters + attention, which grows with T | Activations grow with T | Practical well past what a 24 GiB card allows; `mx.fast.scaled_dot_product_attention` is fused |
| State-space and linear-attention hybrids (Mamba-style, gated linear attention, RWKV-style) | Parameters; linear in T | State size × layers | Works with a plain-MLX scan, but fast versions rely on CUDA/Triton kernels that don’t exist for Metal. Write the scan with `mx.fast.metal_kernel`, or accept a lower MFU at small scale |
| Novel layers you invent | Whatever they do | Whatever they do | Prototype in plain MLX ops, `mx.compile` to fuse elementwise work, write a Metal kernel only once the idea is proven |

Two cautions. First, a new architecture’s MFU on Apple silicon says little about its MFU on NVIDIA hardware, and vice versa. Compare architectures by loss at equal FLOPs (Chapter 6.6), never by wall-clock on one machine. Second, MoE and hybrid designs have their own scaling behavior: treat the 20-tokens-per-parameter rule as a starting point for active parameters, and fit your own curve.

### 12.8 Two or more Macs

MLX supports data-parallel training across Macs over Thunderbolt 5 with RDMA (`mlx.launch`, `mx.distributed`). Each Mac computes gradients on its share of the batch; an all-reduce averages them. For a 337M dense model, the bf16 gradient is 0.67 GB per update. That is small enough for Thunderbolt if updates are a second or more apart. Two Macs should come close to 2× the throughput, but at $22,299 each, compare that against renting (Chapter 14) before buying a second.

### 12.9 What this machine is for

For dense models, pre-training from scratch on this Mac gets you at most what a 3090 gets you, 1.5× sooner. The 512 GB is what opens new work:

| Job | Estimated time at 45 TFLOP/s | On the RTX 3090 |
| --- | --- | --- |
| Pre-train a 480M dense model, compute-optimal | 1 week | 9 days |
| Pre-train a 1B dense model on 20B tokens | 31 days | 46 days, with checkpointing |
| Pre-train an MoE with \~1B active / 8B total parameters on 20B tokens | \~31 days plus routing overhead | Doesn’t fit |
| Scaling-law sweep for a new architecture: 5 models from 10M to 150M, compute-optimal | \~1 day | \~1.5 days |
| Train a 300–500M model at 8–32K context from the start | Days; attention adds FLOPs as context grows | Not practical |
| Continued pre-training of an open 7–8B base on 1B tokens of domain data | \~12 days | Doesn’t fit |
| Full fine-tune (SFT) of an 8B model on 50M tokens | \~15 hours | Doesn’t fit |
| LoRA fine-tune of a 70B model on 20M tokens | \~1.5 days | Doesn’t fit |
| DPO on an 8B model (policy + frozen reference) | Hours to a day | Doesn’t fit |
| Run a 100–400B open model as a judge or synthetic-data generator | Decode is bandwidth-bound: 1.2 TB/s ÷ bytes of active weights | Doesn’t fit |

The pattern: **use the Mac where memory, not compute, is the binding limit.** That means sparse and long-context architectures, post-training (Chapter 11) on models much larger than you could pre-train, continued pre-training of open weights on your domain, long-context experiments, and serving large models for evaluation. For the largest pre-training runs, Chapter 13 is cheaper per FLOP.

### Exercises

1. Run the first-day benchmark (12.3) and replace the planning figures in 12.2 with your measurements.
2. Train the same 50M model with the MLX code in 12.6 and with the reference implementation in PyTorch, on the same data and seed. Compare the loss curves, which should agree within seed noise, and tokens/s.
3. Find the largest dense model whose full training state fits under the wired-memory limit, and compute how long it would take to train compute-optimally at your measured throughput.
