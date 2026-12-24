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
