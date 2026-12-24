## Chapter 5 — Architecture

Use a decoder-only transformer with pre-normalization. Start from the modern dense baseline: RMSNorm, rotary position embeddings (RoPE), a SwiGLU MLP, QK-norm, no biases, and tied embeddings at small scale. Treat each as an ablation candidate. The combination changes both compute and parameter count. This chapter builds that baseline. The complete model, with its training loop, is the reference implementation in Appendix F (`code/ref_gpt.py`). Chapter 16 surveys the alternatives to explore from it, including mixture-of-experts and looped models.

### 5.1 The shape

A model is a token embedding, L identical blocks, a final norm and an output projection back to the vocabulary. Each block is two residual sub-layers:

```
x = x + Attention(Norm(x))
x = x + MLP(Norm(x))
```

The residual stream of width d runs through untouched. Each sub-layer reads a normalized copy of it and adds its output back. Pre-norm (normalizing before the sub-layer) is what lets deep stacks train stably without careful warm-up.

### 5.2 Counting parameters

For a block with n_h query heads of size h_d = d / n_h, n_kv key/value heads, and a SwiGLU MLP of hidden width f:

```latex
N_{\text{block}} = \underbrace{2d^2}_{Q,\ \text{out}} + \underbrace{2\,d\,n_{kv} h_d}_{K,\ V} + \underbrace{3\,d\,f}_{\text{SwiGLU}} + \text{norms}
```

With full multi-head attention (n_kv = n_h) and f = 8d/3, this is 12d² per block, the same as a GPT-2 block with a 4d GELU MLP. So the familiar approximation still holds:

```latex
N \approx 12\,L\,d^{2} + V d
```

Two corrections matter in practice. Rounding f up to a multiple of 256 (for speed, 5.6) adds a few percent: at d = 1,024, f = 2,816 instead of 2,731, so 12.25d² per block. Grouped-query attention with n_kv = n_h / 4 removes 1.5d² per block. The reference implementation's self-test checks the exact formula against the model's parameter count; do the same in your launcher, on a meta-device model, before every run.

> **Reference machine.** The worked-example model is nanoGPT's GPT-2 (`story-first/model.py`): L = 24, d = 1,024, V = 32,768, tied embeddings, learned absolute positions. 302.0M in blocks + 33.6M embedding + 1.0M positions = 336.6M, matching the config's `parameters: 336643072`.

### 5.3 Component choices

| Component | GPT-2 (2019) | Current practice | Why |
| --- | --- | --- | --- |
| Normalization | LayerNorm | RMSNorm | Same quality, simpler, slightly faster |
| Positions | Learned absolute | Rotary (RoPE) on Q and K | Better loss; context can be extended later (11.2) |
| MLP | GELU, 4d hidden | SwiGLU, \~8d/3 hidden (3 matrices) | \~Same parameters, lower loss |
| Biases | In linear layers | None | Fewer parameters, more stable |
| Attention | Multi-head | Multi-head plus QK-norm | QK-norm can reduce attention-logit blow-ups at higher LR |
| KV heads | All heads | Grouped-query (GQA), 4–8 KV heads | Smaller inference KV cache (16.2); little effect on training |
| Embeddings | Tied input/output | Tied for small models, untied above \~1B | Saves V·d parameters |
| Attention kernel | Explicit softmax | Fused (FlashAttention, `scaled_dot_product_attention`) | Memory linear in sequence length |

### 5.4 A modern block in PyTorch

This is the block from the reference implementation. The `cache` argument is used only for generation (Chapter 18) and can be ignored for training.

```python
import torch, torch.nn as nn, torch.nn.functional as F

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
```

The model around it is an `nn.Embedding`, a `ModuleList` of blocks, a final `RMSNorm` and a bias-free output `Linear` whose weight is tied to the embedding. Compute `cos` and `sin` once per forward pass and pass them to every block. With RoPE there is no position-embedding table.

### 5.5 Initialization

Initialize linear and embedding weights from a normal distribution with std 0.02. Scale the output projections of each residual branch (`proj`, `down`) to std 0.02 / √(2L). This keeps the residual stream's variance from growing with depth. At initialization, loss should be close to ln V: ln 32,768 = 10.40. A starting loss far above ln V means the output logits are too large, usually from a missing or wrong initialization. Chapter 7.4 and 16.7 cover μP, which sets per-layer initialization and learning rates so that tuned values transfer across widths.

> **Reference machine.** The running job logged an initial validation loss of 10.60, close enough to ln V to confirm a healthy init.

### 5.6 Shape rules of thumb

- Head dimension 64 or 128.
- Make d, the MLP hidden width and the vocabulary multiples of 64, ideally 128 or 256. Tensor cores pad otherwise, and you pay for the padding.
- Depth-to-width: at fixed parameter count, loss differences between reasonable shapes (for example 24 × 1,024 and 12 × 1,536) are small. Choose the shape that runs faster on your hardware, which you find by benchmarking (Chapter 8.2). Very shallow (under \~8 layers) or very narrow (d under \~512 at 300M+) shapes do lose.
- Keep the context length at 1–4K for pre-training, and extend it at the end (Chapter 11.2).

### Exercises

1. Write a function that returns the exact parameter count for a config, and check it against `sum(p.numel() for p in model.parameters())` for three shapes, with and without GQA.
2. Train two 20M models for the same tokens, one with GPT-2 components and one with the modern block. Compare validation loss and the largest stable learning rate.
3. Remove QK-norm and raise the learning rate until training diverges. Record the largest attention logit just before it does.

**Advanced lab** · [23 · Compare architectures with executable references](23-architecture-lab.md)
