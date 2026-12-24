## Chapter 7 — The training loop

The loop is short: read a batch of windows, run forward and backward under bf16 autocast, accumulate gradients, clip, step AdamW on a warm-up-then-decay schedule. Nearly every way a run goes wrong lives in the settings and the data order, not the code. The reference implementation (Appendix F, `code/ref_gpt.py`) is a complete, resumable version in a single training module with a companion verifier, with a self-test.

### 7.1 The loop, distilled

```python
data = Windows("train.bin", T=cfg.context, seed=cfg.seed)   # seed-fixed window order
opt = torch.optim.AdamW(model.param_groups(), lr=cfg.lr, betas=(0.9, 0.95), fused=True)
for step in range(start, cfg.updates):
    for g in opt.param_groups:
        g["lr"] = lr_at(step, cfg)                          # warm-up, then cosine or WSD
    for m in range(cfg.accum):
        x, y = data.batch(step * cfg.accum + m, cfg.micro_batch, "cuda")  # y = x shifted by one
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        (loss / cfg.accum).backward()
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
```

The objective is next-token cross-entropy at every position; targets are the inputs shifted left by one. The loss is the mean negative log-likelihood in nats per token. Batch k of the run is a pure function of the seed and k, which is what makes resume exact (7.7). `param_groups` applies weight decay to matrices only, not to norms or the embedding.

### 7.2 Settings, and what to consider changing

| Setting | Typical value | Note |
| --- | --- | --- |
| Optimizer | AdamW, β = (0.9, 0.95), ε = 10⁻⁸, fused | β₂ = 0.95 rather than 0.999 tolerates loss spikes better |
| Weight decay | 0.1 on matrices; none on norms, biases, embeddings | Split groups by tensor rank |
| Peak LR | 1–6 × 10⁻⁴ at 100M–1B; lower as models grow | Find it by a sweep (7.4) |
| Warm-up | 0.5–2% of updates, at least a few hundred | Longer is safer at high LR |
| Decay | Cosine to 10% of peak, or WSD | See 7.3 |
| Batch | 0.25–4M tokens; smaller on one GPU | See 7.5 |
| Context | 1–4K for pre-training | Extend late (Chapter 11.2) |
| Precision | bf16 autocast, FP32 master weights, TF32 matmuls | bf16 needs no loss scaling, unlike fp16 |
| Gradient clip | 1.0, error on non-finite | Log the pre-clip norm (Chapter 9.3) |
| Dropout | 0 | Monitor memorization even in a single pass |

> **Reference machine.** `fiction-mixB-337m`: AdamW (0.9, 0.95), weight decay 0.1, peak LR 3 × 10⁻⁴ (the 155M run used 6 × 10⁻⁴), 100 warm-up updates (3.3M tokens; short, but it was stable), cosine to 10%, batch 4 × 8 accumulation × 1,024 = 32,768 tokens, context 1,024, bf16 autocast, clip 1.0, no dropout.

### 7.3 The learning-rate schedule

The schedule matters as much as the peak value. Two good choices:

- **Cosine:** warm up linearly, then follow a half cosine down to about 10% of peak at the final step. Simple and strong, but the total length must be fixed before you start.
- **Warm-up–stable–decay (WSD):** warm up, hold at peak, then decay to near 0 over the last 10–20% of training. It matches or beats cosine at the end (Hägele et al., 2024). Its advantage: you can branch a decay from any stable-phase checkpoint, so one long run yields models at several budgets, and the run can be extended. A decay shaped as 1 − √(progress) does slightly better than linear.

Much of the final loss improvement comes during the decay. A mid-run checkpoint of a cosine run looks worse than it will end up, and a WSD run's stable phase looks worse still; judge runs only after their decay (Chapter 10.6).

### 7.4 Finding the learning rate

Sweep the peak LR on a small proxy (for example 50M parameters, 1B tokens) over powers of 2, for example 1.5, 3, 6 and 12 × 10⁻⁴. Choose the lowest-loss value, then go one step lower for a model several times larger. Too high shows up as spikes or divergence in the first few thousand steps. Too low shows up only at the end, as a worse final loss.

The "go one step lower" rule is a guess. **μP** (maximal update parameterization; Yang et al., 2022) replaces it with a rule: scale each layer's initialization and learning rate with width so that the best LR found on a narrow proxy transfers to wide models. In practice for Adam:

- hidden matrices: LR scaled by d_base / d, initialization std by √(d_base / d);
- embedding and norms: LR unchanged;
- output logits: multiplied by d_base / d (derive a separate readout rule for tied weights, Chapter 24);
- attention scores: 1 / h_d instead of 1 / √h_d.

Tune at d_base (for example 256) and reuse the LR at every width. μP does not transfer across depth or batch size, so keep those in the proxy close to the target, or sweep them separately. Check any μP implementation with a "coordinate check": activation sizes after a few steps should stay flat as width grows.

### 7.5 Batch size

Below the critical batch size, increasing batch can reduce steps with little change in tokens required. Above it, larger batches waste tokens. The critical size grows as loss falls, from tens of thousands of tokens early in training to millions late in large runs. Practical rules:

- On one GPU, gradient accumulation makes any batch size possible at nearly the same cost per token. Use the smallest batch that keeps the GPU efficient: for a few-hundred-million-parameter model, 32K–256K tokens.
- On many GPUs, the batch is set by the number of GPUs times the micro-batch. If it is larger than the critical size, train fewer, larger steps at a higher LR, about √ of the batch factor for Adam (Chapter 13.6).
- **Batch-size warm-up**: start at a quarter or half of the final batch and ramp it up over the first 1–5% of tokens. This saves tokens early, when the critical batch is small. Keep the LR schedule in tokens, not steps, when you do this.

### 7.6 Averaging weights

An exponential moving average (EMA) of the weights, or a plain average of the last few checkpoints, often gives slightly lower loss than the final weights, especially without a full decay. It is cheap to try at the end of a run: average the last 3–10 milestone checkpoints and evaluate. For a WSD run, checkpoint averaging during the stable phase approximates a decay without running one, which is useful for quick evaluations.

```python
@torch.no_grad()
def average(paths):
    sd = [torch.load(p, map_location="cpu")["model"] for p in paths]
    return {k: sum(s[k].float() for s in sd) / len(sd) for k in sd[0]}
```

### 7.7 Exact resume

A multi-day run will be interrupted. Make resume exact: save model, optimizer, step and RNG state together, atomically, by writing a temporary file and then `os.replace` over the checkpoint. Derive the data order from a fixed seed and the step number, so a resumed run sees exactly the batches an uninterrupted one would. Store an identity record (shape, batch, budget, dataset hash) in the checkpoint and refuse to resume on a mismatch. The self-test checks one deterministic CPU configuration. Stopping at update 37 and resuming to 60 gives bit-identical weights to an uninterrupted 60-step run.

### 7.8 Stabilizers

- **z-loss**: a small penalty on the log of the softmax normalizer keeps output logits from drifting large. One line in the loss: `loss = loss + 1e-4 * logits.logsumexp(-1).pow(2).mean()`.
- **QK-norm** (Chapter 5.3) keeps attention logits bounded.
- **No weight decay on embeddings and norms**, and a long enough warm-up.

Wortsman et al. (2023) show that the instabilities that appear at scale (attention-logit growth, output-logit divergence) can be reproduced in small models at high learning rates, so these stabilizers can be tested cheaply on a proxy.

### 7.9 Optimizers beyond AdamW

**Muon** (Jordan, 2024) orthogonalizes each weight matrix's momentum update with a few Newton–Schulz iterations, so every direction in the update has similar size. It set records in public small-GPT speed-runs, and Moonshot (Liu et al., 2025, "Muon is Scalable for LLM Training") reported about 2× compute efficiency over AdamW at scale after adding weight decay and matching update sizes. Use it for hidden matrices only; keep AdamW for embeddings, norms and the output head. Other candidates (Shampoo and SOAP, Lion, schedule-free AdamW) have shown gains in some settings. Any optimizer change needs its own LR sweep and a proxy result on your data before a long run.

### Exercises

1. Run the reference implementation's self-test, then train it on your own packed data for 1,000 updates.
2. Sweep the peak LR over five values on a 20M model and plot final loss against LR. Repeat at 80M and see how far the optimum moves.
3. Train the same model with cosine and with WSD, then branch two more WSD decays from earlier stable-phase checkpoints. Compare all four final losses against compute.
4. Average the last five checkpoints of a run and compare its validation loss with the final checkpoint's.

**Advanced lab** · [24 · Optimization and numerical stability](24-optimization.md)
