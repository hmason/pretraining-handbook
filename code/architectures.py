"""Small mathematical references. Dense masks here demonstrate semantics, not speedups."""
import torch
from torch import nn
from torch.nn import functional as F


class Experts(nn.Module):
    def __init__(self, d, k=2, count=4, shared=False):
        super().__init__()
        self.k = k
        self.router = nn.Linear(d, count, bias=False)
        def expert():
            return nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.bank = nn.ModuleList(expert() for _ in range(count))
        self.shared = expert() if shared else None

    def forward(self, x, dense=False):
        shape = x.shape
        x = x.flatten(0, 1)
        with torch.autocast(x.device.type, enabled=False):
            logits = F.linear(x.float(), self.router.weight.float())
        p = logits.softmax(-1)
        w, ids = p.topk(self.k, dim=-1)
        if self.k > 1:
            w = w / w.sum(-1, keepdim=True)
        if dense:
            gates = torch.zeros_like(p).scatter(1, ids, w)
            out = sum(e(x) * gates[:, i:i+1] for i, e in enumerate(self.bank))
        else:
            out = torch.zeros_like(x)
            for i, expert in enumerate(self.bank):
                row, slot = (ids == i).nonzero(as_tuple=True)
                out.index_add_(0, row, (expert(x[row]) * w[row, slot, None]).to(x.dtype))
        if self.shared:
            out = out + self.shared(x)
        self.load = F.one_hot(ids, len(self.bank)).float().mean((0, 1))
        self.balance = len(self.bank) * (self.load * p.mean(0)).sum()
        self.z = logits.logsumexp(-1).square().mean()
        return out.reshape(shape)


class Mixer(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        self.kind = kind
        self.kv = {"gqa": 2, "mqa": 1}.get(kind, 4)
        self.q = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        if kind == "latent":
            self.low = nn.Linear(d, d//4)
            self.up = nn.Linear(d//4, 2*d, bias=False)
        elif kind in ("delta", "selective"):
            self.controls = nn.Linear(d, 3*d)
        else:
            self.kv_proj = nn.Linear(d, 2*self.kv*(d//4))

    def forward(self, x, reference=False, state=None, return_state=False):
        b, t, d = x.shape
        h = d // 4
        q = self.q(x)
        if self.kind in ("delta", "selective"):
            key, value, gate = self.controls(x).chunk(3, -1)
            key, gate = F.normalize(key, dim=-1), gate.sigmoid()
            delta = self.kind == "delta"
            if state is None:
                state = x.new_zeros((b,d,d) if delta else (b,d))
            ys = []
            for i in range(t):
                if delta:
                    k = key[:, i:i+1]
                    error = value[:, i:i+1] - k @ state
                    state = state + k.transpose(1,2) @ (gate[:, i:i+1] * error)
                    ys.append(q[:, i:i+1] @ state)
                else:
                    state = torch.lerp(state, key[:, i] * value[:, i], gate[:, i])
                    ys.append((q[:, i] * state)[:, None])
            y = self.out(torch.cat(ys, dim=1))
            return (y, state) if return_state else y
        q = q.view(b,t,4,h).transpose(1,2)
        pos = torch.arange(t, device=x.device)
        gap = pos[:, None] - pos[None, :]
        mask = gap >= 0
        if self.kind == "local":
            mask &= gap < 8
        if self.kind == "sparse":
            mask &= (gap < 8) | (pos[None, :] % 8 == 0)
        if self.kind == "latent":
            z = self.low(x)
            if not reference:
                wk, wv = self.up.weight.view(2,4,h,h)
                qz = torch.einsum("bhti,hij->bhtj", q, wk)
                a = F.scaled_dot_product_attention(qz, z[:,None], z[:,None], attn_mask=mask)
                y = torch.einsum("bhtj,hij->bhti", a, wv)
                return self.out(y.transpose(1,2).reshape(b,t,d))
            kv = self.up(z)
        else:
            kv = self.kv_proj(x)
        k,v = kv.view(b,t,2,self.kv,h).permute(2,0,3,1,4)
        k,v = [u.repeat_interleave(4//self.kv, 1) for u in (k,v)]
        if reference:
            scores = (q @ k.transpose(-2,-1)) / h**0.5
            y = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v
        else:
            y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        return self.out(y.transpose(1,2).reshape(b,t,d))


MIXERS = ("dense","gqa","mqa","latent","local","sparse","delta","selective")
PRESETS = {k:[k,k] for k in MIXERS}
PRESETS.update(hybrid=["delta","dense"], window=["local","dense"],
               loop=["dense"], moe=["dense","dense"])


def layout(kind, d, channel=None, norm="layer", loops=None):
    if isinstance(kind, str):
        if kind not in PRESETS:
            raise ValueError(f"unknown architecture {kind}")
        names = PRESETS[kind]
    else:
        names = kind
    if not isinstance(names,list) or not names or any(k not in MIXERS for k in names):
        raise ValueError("supply a nonempty list of supported mixers")
    if type(d)!=int or d<4 or d%4:
        raise ValueError("width must be divisible by four")
    if channel is None:
        channel = "experts" if kind=="moe" else "mlp"
    if loops is None:
        loops = 2 if kind=="loop" else 1
    if type(loops)!=int or loops<1 or channel not in ("experts","mlp","swiglu") or norm not in ("layer","rms"):
        raise ValueError("invalid depth, channel or normalization")
    return names,channel,loops


class SwiGLU(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.up = nn.Linear(d, 4*d)
        self.down = nn.Linear(2*d,d)

    def forward(self,x):
        gate, value = self.up(x).chunk(2,-1)
        return self.down(F.silu(gate)*value)


class Tiny(nn.Module):
    def __init__(self, vocab, kind, d=32, *, channel=None, norm="layer", loops=None, valid_vocab=None):
        super().__init__()
        names,channel,self.loops = layout(kind,d,channel,norm,loops)
        self.valid_vocab = vocab if valid_vocab is None else valid_vocab
        if not 0 < self.valid_vocab <= vocab:
            raise ValueError("vocabulary exceeds physical capacity")
        self.emb = nn.Embedding(vocab,d)
        self.pos = nn.Embedding(128,d)
        self.norm = nn.LayerNorm(d) if norm=="layer" else nn.RMSNorm(d)
        factory = {"mlp":lambda: nn.Sequential(nn.Linear(d,2*d), nn.SiLU(), nn.Linear(2*d,d)),
                   "experts":lambda: Experts(d), "swiglu":lambda: SwiGLU(d)}
        self.layers = nn.ModuleList(nn.ModuleList([Mixer(d,name),factory[channel]()]) for name in names)
        self.head = nn.Linear(d,vocab)

    def forward(self, ids):
        x = self.emb(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))
        self.routing = []
        for _ in range(self.loops):
            for mix, mlp in self.layers:
                x = x + mix(self.norm(x))
                x = x + mlp(self.norm(x))
                if isinstance(mlp, Experts):
                    self.routing.append((mlp.balance, mlp.z))
        logits = self.head(self.norm(x))
        if self.valid_vocab < logits.size(-1):
            invalid = torch.arange(logits.size(-1), device=ids.device) >= self.valid_vocab
            logits = logits.masked_fill(invalid, -torch.inf)
        return logits
