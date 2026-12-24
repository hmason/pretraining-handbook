## Appendix — Reference

### A. Commands on the reference machine

These are the worked-example project's commands; Appendix F's `ref_gpt.py` has the general equivalents.

```bash
cd ~/llm-work/story-first
# Verify a frozen run's data and model on CPU, no training
~/llm/bin/python -u scale/launch_scale.py --config fiction-mixB-337m.json --check
# Smoke test: 30 updates into a scratch directory
~/llm/bin/python -u scale/launch_scale.py --config X.json --smoke ~/llm-work/checkpoints/X-smoke --stop 30
# Resume a run
~/llm/bin/python -u scale/launch_scale.py --config X.json --resume
# Benchmark a shape
~/llm/bin/python scale/bench_3090.py --layers 24 --width 1024 --heads 16 --budget 6000000000
# Sample from a checkpoint
~/llm/bin/python sample.py ~/llm-work/checkpoints/<run>/ckpt.pt 'The fox stopped at the river.'
# Follow a live run
tail -f ~/llm-work/checkpoints/fiction-mixB-337m.run/train.log
```

### B. Three changes to the reference machine's `train.py` for the next run

Recheck resume after each change. Benchmark each in a scratch directory first.

```python
# 1. Compile. Keep saving model.state_dict(), not the compiled wrapper's
#    (its keys gain an "_orig_mod." prefix).
fast = torch.compile(model)
...
with amp():
    _, loss = fast(x, y)

# 2. Log the gradient norm (clip_grad_norm_ already computes it).
gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
...
print(f"update {n}: train {loss_float:.4f}; grad {gnorm.item():.3f}; ...")

# 3. Keep milestone checkpoints on the HDD.
if n % 10_000 == 0:
    shutil.copy2(ckpt, Path("/ext/hilary/llm-ckpt") / out.name / f"ckpt-{n:06d}.pt")
```

### C. Formulas

| Quantity | Formula | Example (337M, 24 × 1,024, V = 32,768) |
| --- | --- | --- |
| Parameters | 12Ld² + Vd (exact form: Chapter 5.2) | 336.6M with learned positions |
| Training compute | 6ND (+ 12LdT per token for attention) | 1.26 × 10¹⁹ FLOPs for 6.23B tokens |
| Compute-optimal size | N ≈ √(C/120), D ≈ 20N | \~325M for that C |
| Scaling fit | L(C) = E + A·C^(−α) | Chapter 6.6 |
| MFU | 6N × tokens/s ÷ peak | 42% on an RTX 3090 |
| Adam memory | 16 bytes × N | 5.4 GB |
| Token-stream size | 2 bytes × D (uint16) | 12.45 GB |
| Loss at init | ln V | 10.40 |
| Bits per byte | Σ nats ÷ (ln 2 × UTF-8 bytes) | Compare across tokenizers |
| KV cache per token | 2 × L × n_kv × h_d × bytes | 96 KB in bf16 |
| Decode ceiling, batch 1 | bandwidth ÷ (weight bytes + KV bytes) | \~1,400 tokens/s on a 3090 |
| MoE training compute | 6 × N_active × D | Memory still 16 bytes × N_total |
| Looped model compute | 6 × (N_prelude + r·N_core + N_coda) × D | Chapter 16.8 |
| Wall-clock | 6ND ÷ (GPUs × peak × MFU) | Chapters 12–13 |
| Rental cost | GPU-hours × $/GPU-hour; \~$1.90 per 10¹⁸ FLOPs on H100 | Chapter 13.2 |

### D. Pre-launch checklist

- [ ] Validation set frozen, document-level, and shared with earlier runs
- [ ] Exact and near-duplicate dedup done; decontamination with a positive control
- [ ] Tokenizer frozen and hashed; round-trip tests pass
- [ ] Token streams written with a manifest of counts, SHA-256s and the validation byte count
- [ ] Config frozen as JSON: shape, LR, schedule, batch, budget, seed, hashes, code commit
- [ ] Parameter count and token budget verified by the launcher
- [ ] Debugging checks pass: overfit one batch, decode a batch, no causal leak, exact resume (Chapter 17.2)
- [ ] LR chosen from a sweep on a proxy model, or transferred with μP
- [ ] Loss predicted from a scaling fit, so a miss is noticed (Chapter 6.6)
- [ ] Smoke run passes, including a resume
- [ ] Free disk at least 2× one checkpoint on fast storage; milestone space on bulk storage
- [ ] Watcher running; run journal started
- [ ] On new hardware: first-day or first-hour benchmark done and planning figures replaced (Chapters 12.3, 13.4)
- [ ] For a new architecture: scaling curve against a dense baseline at equal FLOPs (Chapter 14.5)

### E. Notation

| Symbol | Meaning |
| --- | --- |
| N | Parameters (non-embedding plus embedding unless stated); N_active and N_total for MoE |
| D | Training tokens |
| C | Training compute in FLOPs, ≈ 6ND |
| L | Number of blocks (layers) |
| d | Model width (residual stream size) |
| f | MLP hidden width |
| n_h, n_kv, h_d | Query heads, key/value heads, head dimension (d = n_h × h_d) |
| V | Vocabulary size |
| T | Context length (tokens per window) |
| B | Micro-batch size (windows per forward pass) |
| E, A, α | Irreducible loss, scale and exponent of the scaling law L(C) = E + A·C^(−α) |
| r, k | Loop count of a looped model; passes backpropagated through (Chapter 16.8) |
| β₁, β₂ | Adam's momentum coefficients |
| nats, bits | Loss units: natural log, or log base 2 (1 nat = 1.443 bits) |

### F. Reference implementation

The [lab guide](LABS.md) contains the training, resume, verification and export commands.
Run from the repository root. The printed sources import [corpus.py](code/corpus.py)
for manifest verification and tokenizer controls. Keep it alongside both scripts.
The single-process trainer uses a CPU self-test. Chapter 25 covers distributed operation.

Run `python code/sync_book.py` after editing the scripts. The generator also updates §5.4.

#### F.1 Training and evaluation

```python
"""ref_gpt.py: the handbook's reference pre-training implementation, in one file.

Model (Chapter 5), data loader and training loop (Chapter 7), exact resume (7.7),
evaluation and bits per byte (Chapter 10), KV-cache generation (Chapter 18).

    python ref_gpt.py --data DIR --out DIR [--layers 12 --width 768 ...]   # train
    python ref_gpt.py --out DIR --resume                                    # resume
    python ref_gpt.py --selftest                                            # CPU checks

DIR for --data holds train.bin and val.bin (little-endian uint16 token ids, Chapter 4.4)
plus tokenizer.json and manifest.json from corpus.py.
"""
import argparse, json, math, os, time
from dataclasses import dataclass, asdict
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


# ----------------------------------------------------------------------------- config
@dataclass
class Config:
    vocab: int = 32768
    layers: int = 12
    width: int = 768
    heads: int = 12
    kv_heads: int = 0           # 0 = same as heads; fewer for grouped-query attention (16.2)
    context: int = 1024
    rope_base: float = 10000.0
    # optimization
    lr: float = 6e-4
    min_lr_frac: float = 0.1
    warmup: int = 1000
    schedule: str = "cosine"    # "cosine" or "wsd"
    decay_frac: float = 0.2     # WSD: fraction of updates spent decaying
    updates: int = 10000
    micro_batch: int = 8
    accum: int = 4
    weight_decay: float = 0.1
    clip: float = 1.0
    z_loss: float = 0.0         # e.g. 1e-4 (7.8)
    seed: int = 1337
    eval_every: int = 250
    eval_windows: int = 32
    log_every: int = 10

    def __post_init__(self):
        if min(self.layers,self.width,self.heads,self.context,self.vocab,self.micro_batch,
               self.accum,self.updates,self.eval_windows,self.eval_every,self.log_every) < 1:
            raise ValueError("positive shape and counts required")
        if self.schedule not in ("cosine","wsd") or self.warmup < 0 or not 0 < self.decay_frac <= 1:
            raise ValueError("invalid schedule")
        if not self.kv_heads:
            self.kv_heads = self.heads
        if self.kv_heads<1 or self.width%(2*self.heads) or self.heads%self.kv_heads:
            raise ValueError("RoPE needs even head width and GQA needs divisible head counts")


# ----------------------------------------------------------------------------- model
def rope_tables(T, hd, base=10000.0, device=None, offset=0):
    inv = 1.0 / base ** (torch.arange(0, hd, 2, device=device).float() / hd)
    t = torch.arange(offset, offset + T, device=device).float()
    f = torch.outer(t, inv)                                     # (T, hd/2)
    return f.cos()[None, None], f.sin()[None, None]


def rope(x, cos, sin):                                          # x: (B, H, T, hd)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d, n_head, n_kv=None):
        super().__init__()
        self.h, self.kv, self.hd = n_head, n_kv or n_head, d // n_head
        self.n1, self.n2 = nn.RMSNorm(d, eps=torch.finfo(torch.float32).eps), nn.RMSNorm(d, eps=torch.finfo(torch.float32).eps)
        self.q = nn.Linear(d, self.h * self.hd, bias=False)
        self.kv_proj = nn.Linear(d, 2 * self.kv * self.hd, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.qn, self.kn = nn.RMSNorm(self.hd, eps=torch.finfo(torch.float32).eps), nn.RMSNorm(self.hd, eps=torch.finfo(torch.float32).eps)  # QK-norm
        hidden = 256 * ((8 * d // 3 + 255) // 256)
        self.gate_up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        h = self.n1(x)
        q = self.q(h).view(B, T, self.h, self.hd).transpose(1, 2)
        k, v = self.kv_proj(h).view(B, T, 2, self.kv, self.hd).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q, k = rope(self.qn(q), cos, sin), rope(self.kn(k), cos, sin)
        if cache is not None:                                   # KV cache (Chapter 18)
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        causal = cache is None or T > 1
        if causal and k.shape[2] != T:                          # prefill after a prefix
            raise ValueError("multi-token steps need an empty cache")
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                           enable_gqa=self.kv != self.h)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        g, u = self.gate_up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg.width, cfg.heads, cfg.kv_heads)
                                    for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.width, eps=torch.finfo(torch.float32).eps)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.head.weight = self.emb.weight                      # tied embeddings
        self.apply(self._init)
        for b in self.blocks:                                   # residual branches: 1/sqrt(2L)
            for w in (b.proj.weight, b.down.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * cfg.layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None, caches=None, pos=0):
        T = idx.shape[1]
        cos, sin = rope_tables(T, self.cfg.width // self.cfg.heads, self.cfg.rope_base,
                               idx.device, offset=pos)
        x = self.emb(idx)
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, None if caches is None else caches[i])
        logits = self.head(self.norm(x)).float()
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        if self.cfg.z_loss and self.training:                   # z-loss (7.8)
            loss = loss + self.cfg.z_loss * logits.logsumexp(-1).pow(2).mean()
        return logits, loss

    def param_groups(self):
        """Weight decay on matrices only; none on norms or the (tied) embedding."""
        decay, no_decay, seen = [], [], set()
        for n, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            (decay if p.dim() == 2 and "emb" not in n else no_decay).append(p)
        return [{"params": decay, "weight_decay": self.cfg.weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=0.8, top_p=0.95, use_cache=True, gen=None):
        """Sample n_new tokens. With use_cache, each step feeds one token (Chapter 18)."""
        self.eval()
        caches = [dict() for _ in self.blocks] if use_cache else None
        logits, _ = self(idx, caches=caches)
        out = idx
        for i in range(n_new):
            nxt = sample(logits[:, -1], temperature, top_p, gen)
            out = torch.cat([out, nxt], dim=1)
            if i+1 == n_new:
                break
            if use_cache:
                logits, _ = self(nxt, caches=caches, pos=out.shape[1] - 1)
            else:
                logits, _ = self(out)
        return out


def sample(logits, temperature=0.8, top_p=0.95, gen=None):
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("invalid sampling parameters")
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)
    probs = (logits / temperature).softmax(-1)
    sp, si = probs.sort(-1, descending=True)
    keep = sp.cumsum(-1) - sp < top_p                           # nucleus, always keeps the top token
    sp = sp * keep
    choice = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)
    return si.gather(-1, choice)


def count_params(model):
    return sum(p.numel() for p in model.parameters())          # tied weights counted once


# ----------------------------------------------------------------------------- data
class Windows:
    """Random non-overlapping windows from a flat uint16 token file, in a seed-fixed order.
    Batch k of the run is a pure function of (seed, k), so resume is exact (7.7)."""
    def __init__(self, path, T, seed, rank=0, world=1):
        self.data = np.memmap(path, dtype="<u2", mode="r")
        self.T = T
        n = (len(self.data) - 1) // T
        order = np.arange(n) * T
        np.random.default_rng(seed).shuffle(order)
        if not n or not 0 <= rank < world:
            raise ValueError("empty dataset or invalid rank")
        self.rank, self.world = rank, world
        self.order = order                         # each rank its own slice (8.4)

    def batch(self, k, B, device):
        idx = [self.order[((k * B + i) * self.world + self.rank) % len(self.order)] for i in range(B)]
        x = np.stack([self.data[s:s + self.T + 1] for s in idx]).astype(np.int64)
        x = torch.from_numpy(x).to(device, non_blocking=True)
        return x[:, :-1], x[:, 1:]


def lr_at(step, cfg: Config):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    lo = cfg.lr * cfg.min_lr_frac
    if cfg.schedule == "wsd":                                   # warm-up, stable, linear decay (7.3)
        start = int(cfg.updates * (1 - cfg.decay_frac))
        if step < start:
            return cfg.lr
        return cfg.lr + (lo - cfg.lr) * (step - start) / max(1, cfg.updates - start)
    p = (step - cfg.warmup) / max(1, cfg.updates - cfg.warmup)
    return lo + 0.5 * (cfg.lr - lo) * (1 + math.cos(math.pi * min(p, 1.0)))


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, val_path, cfg, device, windows=None, val_bytes=None):
    """Mean loss on fixed, evenly spaced windows, the same at every checkpoint (10.2).
    Returns nats per token and, if the byte count is known, bits per byte."""
    data = np.memmap(val_path, dtype="<u2", mode="r")
    n = windows or cfg.eval_windows
    T = cfg.context
    if len(data) <= T:
        raise ValueError("validation stream too short")
    starts = np.linspace(0, len(data) - T - 1, n).astype(np.int64)
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for s in starts:
        x = torch.from_numpy(data[s:s + T + 1].astype(np.int64))[None].to(device)
        with autocast(device):
            _, loss = model(x[:, :-1], x[:, 1:])
        total += loss.item() * T
        count += T
    model.train(was_training)
    nats = total / count
    bpb = None
    if val_bytes:   # scale the sampled loss to the whole file: nats/token * tokens/byte / ln 2
        bpb = nats * (len(data) / val_bytes) / math.log(2)
    return nats, bpb


def autocast(device):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


# ----------------------------------------------------------------------------- checkpoints
def identity(cfg, data_dir):
    """What must match for a resume to be valid (7.7)."""
    from corpus import verify, digest
    verify(data_dir, cfg.vocab)
    for split in ("train","val"):
        if os.path.getsize(os.path.join(data_dir, split+".bin")) < 2*(cfg.context+1):
            raise ValueError(f"{split} stream shorter than context + 1")
    man = os.path.join(data_dir, "manifest.json")
    with open(man) as f:
        return dict(config=asdict(cfg), manifest=digest(man),
                    tokenizer_sha256=json.load(f)["tokenizer_sha256"])


def save(path, model, opt, step, cfg, ident, data_dir=None):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                "config": asdict(cfg), "identity": ident, "data_dir": data_dir,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else []}, tmp)
    os.replace(tmp, path)                                       # atomic on POSIX


# ----------------------------------------------------------------------------- training
def train(cfg: Config, data_dir, out_dir, resume=False, device=None, stop=None, quiet=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    ident = identity(cfg, data_dir)

    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.param_groups(), lr=cfg.lr, betas=(0.9, 0.95),
                            fused=device == "cuda")
    step = 0
    if resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        if ck["identity"] != ident:
            raise SystemExit(f"identity mismatch: {ck['identity']} vs {ident}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        torch.set_rng_state(ck["rng"].cpu())
        if device == "cuda" and ck["cuda_rng"]:
            torch.cuda.set_rng_state_all([r.cpu() for r in ck["cuda_rng"]])
    elif os.path.exists(ckpt_path):
        raise SystemExit(f"{ckpt_path} exists; pass --resume or use a new --out")

    man_path = os.path.join(data_dir, "manifest.json")
    with open(man_path) as f:
        val_bytes = json.load(f).get("val_bytes")
    data = Windows(os.path.join(data_dir, "train.bin"), cfg.context, cfg.seed)
    n_params = count_params(model)
    if not quiet:
        print(f"{n_params:,} parameters; {cfg.updates:,} updates of "
              f"{cfg.micro_batch * cfg.accum * cfg.context:,} tokens", flush=True)

    model.train()
    t0, tokens = time.time(), 0
    last = None
    while step < cfg.updates and (stop is None or step < stop):
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for m in range(cfg.accum):
            x, y = data.batch(step * cfg.accum + m, cfg.micro_batch, device)
            with autocast(device):
                _, loss = model(x, y)
            (loss / cfg.accum).backward()
            loss_sum += loss.item() / cfg.accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip,
                                               error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens += cfg.micro_batch * cfg.accum * cfg.context
        last = loss_sum
        if not quiet and step % cfg.log_every == 0:
            tps = tokens / (time.time() - t0)
            print(f"update {step}: train {loss_sum:.4f}; grad {gnorm.item():.3f}; "
                  f"lr {lr:.2e}; {tps:,.0f} tokens/s", flush=True)
        if step % cfg.eval_every == 0 or step == cfg.updates or step == stop:
            nats, bpb = evaluate(model, os.path.join(data_dir, "val.bin"), cfg, device,
                                 val_bytes=val_bytes)
            if not quiet:
                extra = f"; {bpb:.4f} estimated bits/byte" if bpb else ""
                print(f"checkpoint {step}: validation {nats:.4f}{extra}", flush=True)
            save(ckpt_path, model, opt, step, cfg, ident, os.path.abspath(data_dir))
    return model, last


# ----------------------------------------------------------------------------- self-test
def selftest():
    import tempfile
    torch.manual_seed(0)
    scratch = tempfile.TemporaryDirectory()
    tmp = scratch.name
    rng = np.random.default_rng(0)
    # A learnable toy stream: repeated random 16-token phrases, so loss must fall well below ln V.
    V = 264
    phrases = rng.integers(8, V, size=(64, 16))
    stream = phrases[rng.integers(0, 64, size=20000)].reshape(-1)
    stream.astype("<u2").tofile(os.path.join(tmp, "train.bin"))
    val = phrases[rng.integers(0, 64, size=1250)].reshape(-1)
    val.astype("<u2").tofile(os.path.join(tmp, "val.bin"))
    from corpus import fit, digest
    tok_path = os.path.join(tmp, "tokenizer.json")
    fit(["abc"], V).save(tok_path)
    man = dict(tokenizer_sha256=digest(tok_path), vocab=V)
    for split, ids in (("train", stream), ("val", val)):
        man[split + "_tokens"] = len(ids)
        man[split + "_documents"] = 0
        man[split + "_sha256"] = digest(os.path.join(tmp, split + ".bin"))
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f)
    cfg = Config(vocab=V, layers=2, width=64, heads=4, kv_heads=2, context=64, lr=3e-3,
                 warmup=10, updates=60, micro_batch=4, accum=2, eval_every=20,
                 eval_windows=8, log_every=1000)

    # 1. Loss at init is close to ln V (5.5).
    m = GPT(cfg)
    x = torch.from_numpy(stream[:65].astype(np.int64))[None]
    _, l0 = m(x[:, :-1], x[:, 1:])
    print(f"init loss {l0.item():.3f} vs ln V {math.log(V):.3f}")
    assert abs(l0.item() - math.log(V)) < 0.3

    # 2. Training lowers the loss.
    a, la = train(cfg, tmp, os.path.join(tmp, "a"), device="cpu", quiet=True)
    nats, bpb = evaluate(a, os.path.join(tmp, "val.bin"), cfg, "cpu")
    print(f"after {cfg.updates} updates: train {la:.3f}, validation {nats:.3f}")
    assert nats < math.log(V) - 2

    # 3. Exact resume: 37 updates, stop, resume to 60 == 60 straight.
    cfg2 = Config(**{**asdict(cfg), "eval_every": 20})
    train(cfg2, tmp, os.path.join(tmp, "b"), device="cpu", stop=37, quiet=True)
    b, lb = train(cfg2, tmp, os.path.join(tmp, "b"), device="cpu", resume=True, quiet=True)
    same = all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    print(f"exact resume: weights identical = {same}")
    assert same

    # 4. KV-cache generation matches full recomputation (greedy).
    prompt = x[:, :8]
    g1 = a.generate(prompt, 20, temperature=0, use_cache=True)
    g2 = a.generate(prompt, 20, temperature=0, use_cache=False)
    print(f"KV-cache generation matches recompute = {torch.equal(g1, g2)}")
    assert torch.equal(g1, g2)

    # 5. Overfit one batch: loss must go near zero (Chapter 17).
    m = GPT(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    xb = torch.randint(0, V, (2, 33))
    for _ in range(150):
        _, l = m(xb[:, :-1], xb[:, 1:])
        opt.zero_grad(); l.backward(); opt.step()
    print(f"overfit one batch: loss {l.item():.4f}")
    assert l.item() < 0.05

    # 6. Parameter count from the formula (5.2) matches the model.
    d, L = cfg.width, cfg.layers
    hidden = 256 * ((8 * d // 3 + 255) // 256)
    kvd = cfg.kv_heads * (d // cfg.heads)
    per_block = d * d + 2 * d * kvd + d * d + 3 * d * hidden + 2 * d + 2 * (d // cfg.heads)
    formula = L * per_block + V * d + d
    print(f"parameters: model {count_params(a):,}, formula {formula:,}")
    assert formula == count_params(a)
    # 7. No causal leak: changing token 16 must not change logits before it (Chapter 17).
    a.eval()
    xl = x[:, :32].clone(); yl = xl.clone(); yl[0, 16] = (yl[0, 16] + 1) % V
    with torch.no_grad():
        leak = (a(xl)[0][0, :16] - a(yl)[0][0, :16]).abs().max().item()
    print(f"causal leak: {leak:.1e}")
    assert leak == 0.0
    scratch.cleanup()
    print("all checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--manifest-sha256")
    for k, v in asdict(Config()).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        if not a.out:
            ap.error("--out is required")
        if a.resume:
            saved = torch.load(os.path.join(a.out, "ckpt.pt"), map_location="cpu",
                               weights_only=True)
            cfg = Config(**saved["config"])
            for k,v in asdict(cfg).items():
                if getattr(a,k) is not None and getattr(a,k)!=v:
                    ap.error(f"resume changes {k}")
            a.data = a.data or saved.get("data_dir")
        else:
            cfg = Config(**{k: getattr(a, k) for k in asdict(Config()) if getattr(a, k) is not None})
        if not a.data:
            raise SystemExit("--data is required")
        if a.manifest_sha256:
            from corpus import digest
            if digest(os.path.join(a.data,"manifest.json")) != a.manifest_sha256:
                ap.error("unexpected dataset manifest")
        train(cfg, a.data, a.out, resume=a.resume, stop=a.stop)
```

#### F.2 Hugging Face conversion

```python
"""export_hf.py: convert a ref_gpt.py checkpoint to Hugging Face format (Chapter 18.4).

    python export_hf.py ckpt.pt tokenizer.json out_dir

The reference model (RMSNorm, RoPE with half-split rotation, SwiGLU, QK-norm, GQA,
tied embeddings, no biases) has the same layout as Qwen3, so it loads as
Qwen3ForCausalLM. Verify each target runtime before deployment.
"""
import sys
import torch


def hf_config(cfg):
    from transformers import Qwen3Config
    hd = cfg["width"] // cfg["heads"]
    hidden = 256 * ((8 * cfg["width"] // 3 + 255) // 256)
    return Qwen3Config(
        vocab_size=cfg["vocab"], hidden_size=cfg["width"], intermediate_size=hidden,
        num_hidden_layers=cfg["layers"], num_attention_heads=cfg["heads"],
        num_key_value_heads=cfg["kv_heads"], head_dim=hd,
        max_position_embeddings=cfg["context"], rope_theta=cfg["rope_base"],
        rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_base"]},
        rms_norm_eps=torch.finfo(torch.float32).eps,   # nn.RMSNorm's default eps
        tie_word_embeddings=True, attention_bias=False, hidden_act="silu",
        bos_token_id=None, eos_token_id=0, pad_token_id=1)


def convert_state_dict(sd, cfg):
    """Map ref_gpt parameter names and shapes to Qwen3's."""
    hd = cfg["width"] // cfg["heads"]
    kvd = cfg["kv_heads"] * hd
    out = {"model.embed_tokens.weight": sd["emb.weight"],
           "model.norm.weight": sd["norm.weight"],
           "lm_head.weight": sd["emb.weight"]}               # tied
    for i in range(cfg["layers"]):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        k, v = sd[p + "kv_proj.weight"].split(kvd, dim=0)     # rows: K first, then V
        gate, up = sd[p + "gate_up.weight"].chunk(2, dim=0)   # gate first, then up
        out.update({
            q + "input_layernorm.weight": sd[p + "n1.weight"],
            q + "post_attention_layernorm.weight": sd[p + "n2.weight"],
            q + "self_attn.q_proj.weight": sd[p + "q.weight"],
            q + "self_attn.k_proj.weight": k,
            q + "self_attn.v_proj.weight": v,
            q + "self_attn.o_proj.weight": sd[p + "proj.weight"],
            q + "self_attn.q_norm.weight": sd[p + "qn.weight"],
            q + "self_attn.k_norm.weight": sd[p + "kn.weight"],
            q + "mlp.gate_proj.weight": gate,
            q + "mlp.up_proj.weight": up,
            q + "mlp.down_proj.weight": sd[p + "down.weight"],
        })
    return {k: v.contiguous() for k, v in out.items()}


def export(ckpt_path, tokenizer_path, out_dir, dtype=torch.bfloat16):
    from transformers import Qwen3ForCausalLM, PreTrainedTokenizerFast
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    from corpus import verify_tokenizer
    verify_tokenizer(tokenizer_path, cfg["vocab"], ck["identity"]["tokenizer_sha256"])
    model = Qwen3ForCausalLM(hf_config(cfg))
    missing, unexpected = model.load_state_dict(convert_state_dict(ck["model"], cfg), strict=False)
    missing = [m for m in missing if m != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    model.to(dtype).save_pretrained(out_dir)
    if tokenizer_path:
        tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path,
                                      eos_token="<|endofdocument|>", pad_token="<|padding|>")
        if tok.eos_token_id != 0 or tok.pad_token_id != 1 or len(tok) != cfg["vocab"]:
            raise ValueError("HF tokenizer mismatch")
        tok.save_pretrained(out_dir)
    return model


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: export_hf.py ckpt.pt tokenizer.json out_dir")
    export(*sys.argv[1:])
```

### G. Glossary

| Term | Meaning |
| --- | --- |
| Active parameters | In an MoE model, the parameters used for one token; they set compute per token (16.3) |
| Annealing | Shifting to the highest-quality data during the final learning-rate decay (11.1) |
| Bits per byte | Loss normalized by UTF-8 bytes, comparable across tokenizers (10.2) |
| BPE | Byte-pair encoding: a tokenizer built by repeatedly merging the most frequent adjacent pair (4.1, 15.3) |
| Causal mask | The rule that each position attends only to earlier positions |
| Chinchilla-optimal | About 20 training tokens per parameter for a fixed compute budget (6.2) |
| Critical batch size | The batch size above which larger batches waste tokens (7.5) |
| Decontamination | Removing evaluation text from training data (3.5) |
| DPO | Direct preference optimization: preference tuning without a reward model (11.6) |
| FSDP | Fully sharded data parallel: parameters, gradients and optimizer state split across GPUs (13.5) |
| GQA | Grouped-query attention: fewer key/value heads than query heads (16.2) |
| GRPO | Group relative policy optimization: the RL algorithm common in reasoning models (16.10) |
| KV cache | Stored keys and values of earlier tokens, so generation does not recompute them (18.1) |
| Looped model | A model that runs the same block several times per token (16.8) |
| MFU | Model FLOPs utilization: useful training FLOP/s over peak (8.1) |
| MoE | Mixture-of-experts: many MLPs per layer, a router picks a few per token (16.3) |
| μP | Maximal update parameterization: scaling rules that make tuned hyperparameters transfer across width (7.4) |
| Nats | Loss in natural-log units; divide by ln 2 for bits |
| Pre-norm | Normalizing a sub-layer's input rather than its output (5.1) |
| QK-norm | Normalizing queries and keys per head before attention (5.3) |
| RoPE | Rotary position embeddings: positions encoded by rotating query and key pairs (5.3) |
| SFT | Supervised fine-tuning on prompt–response pairs (11.4) |
| SwiGLU | A gated MLP: down(silu(gate(x)) × up(x)) (5.3) |
| WSD | Warm-up–stable–decay learning-rate schedule (7.3) |
| z-loss | A penalty on the log of the softmax normalizer that penalizes large log normalizers (7.8) |

### H. Further reading

Use the linked papers to check the data, objectives and hardware behind each claim.

**Scaling and data**
- [DataComp-LM](https://arxiv.org/abs/2406.11794) for comparable data experiments and [OLMo](https://arxiv.org/abs/2402.00838) for publishing training artifacts.
- Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) (2020)
- Hoffmann et al., [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) ("Chinchilla", 2022)
- Muennighoff et al., [*Scaling Data-Constrained Language Models*](https://arxiv.org/abs/2305.16264) (2023), on repeating data
- Gadre et al., [*Language models scale reliably with over-training and on downstream tasks*](https://arxiv.org/abs/2403.08540) (2024)
- Penedo et al., [*The FineWeb Datasets*](https://arxiv.org/abs/2406.17557) (2024), on web data filtering
- Xie et al., [*DoReMi*](https://arxiv.org/abs/2305.10429) (2023), and Liu et al., [*RegMix*](https://arxiv.org/abs/2407.01492) (2024), on choosing data mixtures
- Maini et al., [*Rephrasing the Web*](https://arxiv.org/abs/2401.16380) (2024), on synthetic rephrasing
- Ding et al., [*Fewer Truncations Improve Language Modeling*](https://arxiv.org/abs/2404.10830) (2024), on packing

**Recipes and implementations**
- Karpathy, [*nanoGPT*](https://github.com/karpathy/nanoGPT) and [*build-nanogpt*](https://github.com/karpathy/build-nanogpt)
- Llama Team (Grattafiori et al.), [*The Llama 3 Herd of Models*](https://arxiv.org/abs/2407.21783) (2024); Team OLMo, [*2 OLMo 2 Furious*](https://arxiv.org/abs/2501.00656) (2024), for full recipes at scale
- Ben Allal et al., [*SmolLM2: When Smol Goes Big*](https://arxiv.org/abs/2502.02737) (2025), on data-centric training of small models
- Biderman et al., [*Pythia*](https://arxiv.org/abs/2304.01373) (2023), a suite of models with all checkpoints released

**Optimization and stability**
- Yang et al., [*Tensor Programs V*](https://arxiv.org/abs/2203.03466) (μP, 2022)
- Hägele et al., [*Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*](https://arxiv.org/abs/2405.18392) (2024), on WSD
- Wortsman et al., [*Small-scale proxies for large-scale Transformer training instabilities*](https://arxiv.org/abs/2309.14322) (2023)
- Jordan, [*Muon*](https://kellerjordan.github.io/posts/muon/) (2024); Liu et al., [*Muon is Scalable for LLM Training*](https://arxiv.org/abs/2502.16982) (2025)
- Dettmers et al., [*8-bit Optimizers via Block-wise Quantization*](https://arxiv.org/abs/2110.02861) (2021)

**Tokenization**
- Sennrich et al., [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909) (2016); Kudo, [*Subword Regularization*](https://arxiv.org/abs/1804.10959) (2018)
- Pagnoni et al., [*Byte Latent Transformer*](https://arxiv.org/abs/2412.09871) (2024)

**Architectures**
- Ainslie et al., [*GQA*](https://arxiv.org/abs/2305.13245) (2023); DeepSeek-AI, [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434) (2024), on multi-head latent attention
- Fedus et al., [*Switch Transformers*](https://arxiv.org/abs/2101.03961) (2021); Zoph et al., [*ST-MoE*](https://arxiv.org/abs/2202.08906) (2022); Dai et al., [*DeepSeekMoE*](https://arxiv.org/abs/2401.06066) (2024); DeepSeek-AI, [*DeepSeek-V3*](https://arxiv.org/abs/2412.19437) (2024)
- Gu & Dao, [*Mamba*](https://arxiv.org/abs/2312.00752) (2023); Dao & Gu, [*Transformers are SSMs*](https://arxiv.org/abs/2405.21060) (Mamba-2, 2024); Yang et al., [*Gated Delta Networks*](https://arxiv.org/abs/2412.06464) (2024)
- Dehghani et al., [*Universal Transformers*](https://arxiv.org/abs/1807.03819) (2018); Giannou et al., [*Looped Transformers as Programmable Computers*](https://arxiv.org/abs/2301.13196) (2023); Geiping et al., [*Scaling up Test-Time Compute with Latent Reasoning*](https://arxiv.org/abs/2502.05171) (2025); Saunshi et al., [*Reasoning with Latent Thoughts*](https://arxiv.org/abs/2502.17416) (2025); Zhu et al., [*Scaling Latent Reasoning via Looped Language Models*](https://arxiv.org/abs/2510.25741) (Ouro, 2025)

**After pre-training and reasoning**
- Hu et al., [*LoRA*](https://arxiv.org/abs/2106.09685) (2021); Dettmers et al., [*QLoRA*](https://arxiv.org/abs/2305.14314) (2023)
- Rafailov et al., [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290) (2023)
- Shao et al., [*DeepSeekMath*](https://arxiv.org/abs/2402.03300) (2024), introducing GRPO; DeepSeek-AI, [*DeepSeek-R1*](https://arxiv.org/abs/2501.12948) (2025)

**Evaluation and inference**
- EleutherAI, [*lm-evaluation-harness*](https://github.com/EleutherAI/lm-evaluation-harness); Biderman et al., [*Lessons from the Trenches*](https://arxiv.org/abs/2405.14782) (2024)
- Kwon et al., [*vLLM / PagedAttention*](https://arxiv.org/abs/2309.06180) (2023); [*llama.cpp*](https://github.com/ggml-org/llama.cpp)
- Frantar et al., [*GPTQ*](https://arxiv.org/abs/2210.17323) (2022); Lin et al., [*AWQ*](https://arxiv.org/abs/2306.00978) (2023)

**Hardware and frameworks**
- The [MLX documentation](https://ml-explore.github.io/mlx/), and PyTorch's FSDP2 and `torch.distributed.checkpoint` tutorials
