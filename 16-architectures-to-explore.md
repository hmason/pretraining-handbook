## Chapter 16 — Architectures to explore

The dense transformer of Chapter 5 is the baseline every new design has to beat, and it is hard to beat. Most published gains come from changing one of four things: how tokens exchange information (attention and its replacements), how much of the network each token uses (mixture-of-experts), how deep the computation runs per token (depth, recurrence, looping), and what the model is trained to predict (more than one next token, or something other than left-to-right text). This chapter maps those choices and says what each buys and costs. It covers mixture-of-experts in depth, and gives looped models and reasoning models a section each, since both change how much compute goes into each answer. It is independent of hardware; Chapters 12–14 say where each idea is cheap to try.

Use [Appendix H](19-reference.md) for primary papers. The simplified implementations in Chapter 23 isolate individual mechanisms. Named model configurations are examples, and architectural rankings are hypotheses to test.

### 16.1 The design space

A decoder-only language model is a stack of blocks over a residual stream. Each block has a **token mixer** (moves information between positions) and a **channel mixer** (transforms each position on its own). Nearly every architecture idea changes one row of this table:

| Component | Baseline (Chapter 5) | Alternatives this chapter covers |
| --- | --- | --- |
| Token mixer | Causal softmax attention, all heads, full context | GQA, MQA, MLA; sliding-window and sparse attention; linear attention; state-space models; hybrids (16.2, 16.5) |
| Channel mixer | Dense SwiGLU MLP | Mixture-of-experts: routed, fine-grained, shared experts (16.3–16.4) |
| Positions | RoPE | RoPE scaling, partial RoPE, no positions in some layers (16.6) |
| Depth | L distinct blocks, each run once | Shared or looped blocks, adaptive depth, recurrent depth (16.7, 16.8) |
| Residual and norms | Pre-norm RMSNorm, one residual stream | Extra post-norms, QK-norm, logit soft-capping, multiple residual streams (16.7) |
| Objective | Next token, left to right | Multi-token prediction; diffusion over whole sequences (16.9) |

Each change has three costs to count separately: **training FLOPs per token**, **parameters held in memory**, and **inference cost per generated token** (dominated by memory traffic, mostly the KV cache and active weights). A design can be cheaper on one and dearer on another, which is why “better” needs a unit (16.11).

### 16.2 Attention variants

Attention is the one component whose cost grows with context: FLOPs grow with T², and the KV cache that inference keeps grows with T. Most attention variants trade a little quality for a smaller cache, less compute, or both.

**Sharing keys and values.** Multi-head attention (MHA) stores a key and a value for every head. Multi-query attention (MQA) shares one K/V head across all query heads. Grouped-query attention (GQA) shares each K/V head across a group of query heads. GQA with 8 K/V groups is the current default for dense models: nearly MHA quality at a fraction of the cache.

**Compressing keys and values.** Multi-head latent attention (MLA; DeepSeek-V2 and V3) projects keys and values down to one small latent vector per token, caches only that, and projects it back up per head when computing attention. A small separate key carries the rotary position information.

KV cache per token, per layer, for a model with d = 4,096 and 32 query heads of size 128:

| Scheme | Values cached per token per layer | Relative to MHA |
| --- | --- | --- |
| MHA (32 K/V heads) | 2 × 32 × 128 = 8,192 | 1 |
| GQA, 8 groups | 2 × 8 × 128 = 2,048 | 1/4 |
| MQA (1 K/V head) | 2 × 128 = 256 | 1/32 |
| MLA (latent 512 + rotary key 64, as in DeepSeek-V3) | 576 | \~1/14 |

**Restricting what each token attends to.**

- **Sliding-window (local) attention**: each token sees only the previous w tokens, so its cache is bounded by w. Interleave local layers with occasional global ones; [Gemma 3](https://arxiv.org/abs/2503.19786) uses five local layers (window 1,024) per global layer. Information still travels the full context through the global layers and through depth.
- **Sparse attention**: each query attends to a selected subset of earlier tokens: blocks picked by a cheap scorer, a compressed summary of the rest, and a local window. [Native Sparse Attention](https://arxiv.org/abs/2502.11089) and the sparse attention in DeepSeek-V3.2 train the selection end to end. The value appears at long context, 32K and beyond.
- **Attention sinks**: models put large attention weight on the first few tokens regardless of content. Keep them in the window when evicting KV entries, or give the model an explicit learnable sink.

**Changing the attention function itself.** Differential attention (2024) takes the difference of two softmax maps to cancel attention noise. Gated attention multiplies the attention output by a learned, input-dependent gate, which several recent models use for stability and to suppress attention sinks. Both are cheap to add to the Chapter 5 block and to ablate.

What to explore first: compare GQA against MHA on the target workload. Chapter 23 shows an observed ranking change across two widths. Interleaved local/global attention, and gated attention, are the cheapest variants that still give an informative ablation at 100M scale.

### 16.3 Mixture-of-experts: the idea

A mixture-of-experts (MoE) layer replaces the dense MLP with E smaller MLPs (**experts**) and a **router** that sends each token to k of them. Every token still passes through attention and through k experts, but the other E − k experts do nothing for it. Parameters grow with E; expert computation per token scales with k at fixed expert width. Router cost also depends on E.

```latex
C_{\text{train}} \approx 6\,N_{\text{active}}\,D, \qquad \text{memory} \approx 16\ \text{bytes} \times N_{\text{total}}
```

At equal training compute, conditional capacity can improve loss. Measure the benefit on the target mix and include the extra routing cost. The price is memory (all experts must be held, for training and inference), communication (tokens move to wherever their experts live), and harder training dynamics (16.4). It is now the dominant design for large open models:

| Model | Total / active parameters | Experts per MoE layer | Routed per token | Shared experts |
| --- | --- | --- | --- | --- |
| Switch Transformer (2021) | Up to 1.6T | Up to 2,048 | 1 | 0 |
| Mixtral 8×7B (2023) | 47B / 13B | 8 | 2 | 0 |
| OLMoE (2024) | 7B / 1.3B | 64 | 8 | 0 |
| DeepSeek-V3 (2024) | 671B / 37B | 256 | 8 | 1 |
| Qwen3-235B-A22B (2025) | 235B / 22B | 128 | 8 | 0 |
| gpt-oss-120b (2025) | 117B / 5.1B | 128 | 4 | 0 |
| Qwen3-Next-80B-A3B (2025) | 80B / \~3B | 512 | 10 | 1 |

The trend is visible down the table: **more and smaller experts**, more of them chosen per token, and sparser activation (Qwen3-Next activates under 4% of its parameters). The gpt-oss and Qwen3-Next rows were checked against their model cards and release notes; the rest are from memory.

### 16.4 Mixture-of-experts: the details

**Routing.** The router is a linear layer from d to E scores. Two common forms:

- **Softmax top-k**: softmax over E scores and keep the k largest. For k > 1, renormalize them. For top-1 retain its probability to preserve task gradients. Used by Mixtral, Qwen3 and most others.
- **Sigmoid gates**: score each expert independently with a sigmoid, pick the top k, and normalize among them. Used by DeepSeek-V3. It decouples experts’ scores from each other.

Route in fp32: the router’s logits are small differences between large numbers, and bf16 rounding flips choices.

**Load balancing.** Left alone, routers collapse: a few experts get most tokens, train faster, and attract still more. Three remedies, often combined:

1. **Auxiliary loss** (Switch Transformer): add α × E × Σᵢ fᵢPᵢ, where fᵢ is the fraction of routing assignments to expert i and Pᵢ the mean router probability for it. The unweighted term equals 1 under perfect balance. The weighted contribution is α. α ≈ 0.01.
2. **Router z-loss** (ST-MoE): a small penalty, about 10⁻³ × the mean squared log-sum-exp of the router logits, keeps logits from growing and stabilizes training.
3. **Auxiliary-loss-free balancing** (DeepSeek-V3): add a per-expert bias to the scores, used only to choose experts, not to weight them. After each step, lower the bias of overloaded experts and raise underloaded ones by a small fixed amount. Balance without a loss term that fights the language-modeling objective.

**Capacity.** Hardware wants equal work per expert, so some systems give each expert a fixed **capacity** (capacity factor × N × k ÷ E tokens) and drop or pass through the overflow. Dropping tokens hurts quality. Modern implementations are **dropless**: they group tokens by expert and run variable-size matmuls (MegaBlocks; grouped GEMM kernels).

**Granularity and shared experts.** Splitting each expert into m smaller ones and routing to m times as many keeps compute fixed but gives the router far more combinations to choose from. Fine-grained MoE is consistently better at equal compute, up to a point (DeepSeekMoE, 2024; Krajewski et al., 2024). One or two **shared experts** that every token uses can absorb common knowledge, leaving routed experts free to specialize.

**Where to put MoE layers.** Usually every layer’s MLP, sometimes every other layer, often with the first one to three layers kept dense, since early-layer routing is unstable and gains little.

**Upcycling.** Initialize an MoE from a trained dense model by copying its MLP into every expert, then continue training (sparse upcycling, 2022). Useful when a good dense checkpoint exists. MoE trained from scratch usually wins at large budgets.

**A reference MoE layer.** It drops into the Chapter 5 block in place of the MLP. It loops over experts for clarity: correct, but slow at scale, where grouped-GEMM kernels replace the loop. It returns the balancing and z-loss terms for the training loop to add to the cross-entropy.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.gate_up = nn.Linear(d, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)

class MoE(nn.Module):
    """Top-k routed experts plus optional always-on shared experts."""
    def __init__(self, d, hidden, n_experts=8, top_k=2, n_shared=0):
        super().__init__()
        self.k = top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(d, hidden) for _ in range(n_experts))
        self.shared = nn.ModuleList(SwiGLU(d, hidden) for _ in range(n_shared))

    def forward(self, x):                                  # x: (B, T, d)
        B, T, d = x.shape
        x = x.reshape(-1, d)                               # (N, d), N = B*T tokens
        with torch.autocast(x.device.type, enabled=False):
            logits = F.linear(x.float(), self.router.weight.float())
        probs = logits.softmax(dim=-1)                     # (N, E)
        w, idx = probs.topk(self.k, dim=-1)                # (N, k)
        if self.k > 1:  # at k=1, p/p would erase the task gradient
            w = w / w.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (idx == e).nonzero(as_tuple=True) # tokens routed to expert e
            if tok.numel():
                y = (expert(x[tok]) * w[tok, slot, None]).to(x.dtype)
                out.index_add_(0, tok, y)
        for s in self.shared:
            out = out + s(x)
        # Switch-style load-balancing loss: E * sum_i f_i * P_i (= 1 when perfectly balanced)
        E = probs.shape[-1]
        f = F.one_hot(idx, E).float().sum(dim=(0, 1)) / idx.numel()    # fraction of assignments
        P = probs.mean(dim=0)                                           # mean router probability
        aux = E * (f * P).sum()
        z = torch.logsumexp(logits, dim=-1).pow(2).mean()               # router z-loss
        return out.reshape(B, T, d), aux, z
```

In training: `loss = ce + 0.01 * aux_sum + 1e-3 * z_sum`, summed over MoE layers. Log every expert’s share of tokens per layer, next to the loss: a share falling toward zero is a dead expert, and the first sign of router collapse. Count parameters both ways, and use active parameters for N in every compute calculation (Chapter 6).

**MoE experiments worth running at small scale**, each at equal active compute against a dense baseline:

1. Dense vs. MoE, 8 experts top-2, at two or three sizes: tests for a gain on your data and sets the baseline curve.
2. Granularity: 8 experts top-2 vs. 32 top-8 vs. 64 top-16, same active and total parameters.
3. Shared expert vs. none.
4. Balancing: auxiliary loss vs. bias-based vs. both.
5. Top-k: 1 vs. 2 vs. 4 at fixed active parameters.

### 16.5 Beyond attention: recurrent, state-space and hybrid models

Attention keeps every past token. A **recurrent** token mixer instead compresses the past into a fixed-size state, updated once per token. That makes inference cost per token constant in context length and needs no KV cache. The price is that a fixed state can’t hold everything, so exact recall over long contexts suffers.

| Family | State update, in words | Examples |
| --- | --- | --- |
| Linear attention | Add each token’s key ⊗ value to a matrix state; read with the query | Linear Transformer (2020), RetNet (2023) with decay |
| Selective state-space models | A per-channel recurrence whose decay and input gates depend on the token | Mamba (2023), Mamba-2 (2024) |
| Delta-rule models | Overwrite the state’s association for the current key, rather than only adding | DeltaNet, Gated DeltaNet (2024) |
| Modern RNNs | Gated recurrences built for parallel training | RWKV (through v7, 2025), xLSTM (2024) |

All of them train in parallel over the sequence: they reformulate the recurrence as a chunked scan or a masked matrix product. Speed then depends on a fused kernel. Mamba-2 makes the link to attention explicit (structured state-space duality): a selective SSM is a form of linear attention with a structured mask.

**The known weakness is recall.** On synthetic tests of associative recall and copying, fixed-state models fall behind attention as the number of facts to remember grows (Arora et al., 2023; Jelassi et al., 2024). Delta-rule updates narrow the gap, but don’t close it.

**Hybrids** keep a few attention layers for recall and use recurrent layers everywhere else:

| Model | Mix |
| --- | --- |
| Jamba (2024) | 1 attention layer per 7 Mamba layers, with MoE |
| Nemotron-H (2025) | Mostly Mamba-2, with a small share of attention layers |
| Qwen3-Next (2025) | 3 Gated DeltaNet layers per gated-attention layer, with very sparse MoE |

This is the most active direction in token mixing, and the one with most open questions: which ratio, which layers get attention, and whether recall-heavy tasks hold up at long context. A hybrid at 100–300M parameters, compared with a dense baseline on loss and on a recall benchmark, is an informative and affordable experiment.

### 16.6 Positions and long context

RoPE (Chapter 5) is the default. The live questions are how to extend it and where to drop it.

- **Extension.** Raise the rotary base before long-context training (Chapter 11.2), or rescale frequencies with methods such as position interpolation, NTK-aware scaling and YaRN, which extend a trained model’s context with little extra training.
- **Partial RoPE.** Rotate only part of each head’s dimensions and leave the rest position-free, which some models find generalizes better to long context.
- **No positions in some layers.** Interleaved designs sometimes use RoPE in local-attention layers and no position encoding in global layers, which then attend by content alone.
- **Measure long context directly.** Validation loss at the training length says little about 128K. Use needle-in-a-haystack retrieval, multi-key recall and long-document question answering, at several lengths beyond the training context.

### 16.7 Depth, residuals and normalization

- **Normalization placement.** Pre-norm (Chapter 5) is standard. Adding a norm after each sub-layer as well (“sandwich” norm, as in Gemma 2 and 3), together with QK-norm, improves stability at high learning rates. Gemma 2 also soft-caps attention and output logits (scaling through a tanh) to bound them.
- **Multiple residual streams.** Hyper-connections (2024) replace the single residual stream with several, mixed by learned weights. They report faster convergence.
- **Adaptive depth.** Mixture-of-depths (2024) lets a router skip a block for some tokens, saving compute on easy tokens. Early-exit designs stop at an intermediate layer when the prediction is already confident.
- **Shared and looped depth.** Reusing one block’s weights several times (Universal Transformer, looped transformers) decouples depth from parameter count. Recurrent-depth models loop a block a variable number of times at inference, so they can spend more compute on harder inputs. Section 16.8 covers looped models in full.
- **Hyperparameter transfer.** Architectures differ in their best learning rate, and an untuned comparison usually measures that difference rather than the architecture. μP (Yang et al., 2022) parameterizes width so that the best learning rate transfers from small to large models. Use it, or sweep the learning rate for every architecture separately (Chapter 7.4).

### 16.8 Looped models

A looped model runs the same block, or a small group of blocks, several times in a row, feeding each pass's output into the next. Depth stops being tied to parameter count: a 4-block core looped 8 times does the computation of 32 blocks but holds the weights of 4. Looped models are also called recurrent-depth or recursive transformers. They are the main architectural route to spending more compute per token without generating more tokens, which is why they come up in both this section and 16.10 (reasoning models).

**The accounting changes.** For a looped core of n_core blocks run r times, plus a prelude and coda of distinct blocks:

- **Parameters** are those of the prelude, core and coda: N = N_prelude + N_core + N_coda.
- **Training and inference FLOPs** scale with effective depth: about 6 · (N_prelude + r · N_core + N_coda) · D for training. This assumes full backpropagation. With gradients through only k of r passes the core term is approximately (2r + 4k) · N_core · D for k ≤ r. Add projections, attention and recomputation separately.
- **The KV cache** grows with effective depth too, since each pass's attention layers have their own keys and values. Sharing the cache across passes, or caching only the last pass, is a design choice that trades quality for memory.
- **Weight traffic** depends on cache residency. A core too large for fast memory can require a fresh read on each pass even though its stored weights are shared. Measure memory traffic as r increases.

So a looped model is cheap in memory and expensive in compute. Compare it with a dense model at equal FLOPs and at equal parameters; they answer different questions (16.11).

**What looping is good for.** Theory and small-scale results point the same way. Looped transformers can simulate algorithms step by step (Giannou et al., 2023, "Looped transformers as programmable computers"), and they generalize to longer inputs on algorithmic tasks better than ordinary transformers. Saunshi et al. (2025) found that a k-layer block looped L times nearly matches a kL-layer model on reasoning tasks, while doing worse on knowledge and memorization: **loops buy reasoning; parameters buy knowledge**. That split is the main hypothesis to test in any looped design.

**Models and results.**

| Model | Year | Design | Notable |
| --- | --- | --- | --- |
| Universal Transformer | 2018 | One block looped, with adaptive computation time (ACT) halting per position | First looped transformer; strong on algorithmic tasks |
| ALBERT | 2019 | All layers share one set of weights, fixed depth | Shared weights to save parameters, not to add compute |
| Relaxed Recursive Transformers | 2024 | A pretrained model converted to a looped one by tying layers, with a small LoRA per pass | Recovers most of the original quality from fewer unique weights |
| [Huginn-0125](https://arxiv.org/abs/2502.05171) | 2025 | 3.5B; prelude 2 blocks, core 4, coda 2; input injected each pass; trained on 800B tokens | Accuracy on reasoning benchmarks rises with test-time loops |
| Mixture-of-Recursions | 2025 | A router picks how many passes each token gets | Adaptive depth per token; smaller KV cache, higher throughput |
| Ouro (LoopLM) | 2025 | 1.4B and 2.6B; shared stack looped 4 times; learned exit gate; 7.7T tokens | The authors report matching 4B and 8B dense models on most benchmarks |
| HRM, TRM | 2025 | Tiny task-specific recursive networks (27M and 7M parameters), trained on puzzles, not text | TRM: 45% on ARC-AGI-1 and 8% on ARC-AGI-2 with a 2-layer network |

HRM and TRM are not language models. They show how far recursion can go on structured puzzles with few parameters; whether that carries over to language is open. Later analysis of Huginn (Lu et al., 2025) found that extra loops gave only small gains on tasks where written chain-of-thought helps a lot, so the gap between latent and written reasoning is still large.

**Design choices.**

- **Prelude and coda.** Distinct blocks before and after the loop map tokens into and out of the space the core works in. Huginn uses 2 blocks each; most designs use 1–4.
- **Input injection.** Feed the prelude's output into every pass, by concatenation and a projection or by adding it, so the core cannot drift away from the input. Without it, deep loops forget what they were computing about.
- **Initial state.** Start the loop state from zeros or small random noise. Huginn uses noise, so the model learns not to depend on the exact starting point.
- **How many loops to train with.** A fixed r gives a model that only works at r. Sampling r per step teaches it to work at many depths and to keep improving, or at least stay stable, beyond the training mean. Huginn samples r from a heavy-tailed log-normal Poisson distribution with a mean of 32.
- **Truncated backprop through depth.** Running the first r − k passes without gradients and backpropagating only through the last k (Huginn uses k = 8) keeps activation memory fixed when r is large. The prelude still gets gradients through the injected input.
- **Stability.** Deep loops are deep networks. Normalize the state after each pass, use sandwich norm and QK-norm (16.7), and check that the state does not grow with r.
- **When to stop.** Options are a fixed r, an ACT-style halting unit, a learned exit gate (Ouro trains one with an entropy regularizer so it does not collapse to always exiting early or late), or stopping when the next-token distribution stops changing between passes (a KL threshold, as Huginn uses at inference). Per-token exits complicate KV-cached decoding, since a later token may attend to a pass an earlier token skipped; the usual fix is to reuse that token's last computed keys and values.
- **Per-pass specialization.** Fully shared weights can be too rigid. A pass-index embedding, or a small LoRA per pass as in Relaxed Recursive Transformers, gives each pass some freedom at little parameter cost.

**A reference looped model.** It reuses the Chapter 5 `Block` and `rope_tables`. It samples the loop count during training, backpropagates through the last k passes only, and has an adaptive exit for inference.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class LoopedLM(nn.Module):
    """Prelude -> core blocks looped r times (shared weights) -> coda."""
    def __init__(self, vocab, d, n_head, n_prelude=2, n_core=4, n_coda=2,
                 mean_loops=8, backprop_loops=4):
        super().__init__()
        self.hd, self.mean_loops, self.k = d // n_head, mean_loops, backprop_loops
        self.emb = nn.Embedding(vocab, d)
        self.prelude = nn.ModuleList(Block(d, n_head) for _ in range(n_prelude))
        self.core = nn.ModuleList(Block(d, n_head) for _ in range(n_core))
        self.coda = nn.ModuleList(Block(d, n_head) for _ in range(n_coda))
        self.inject = nn.Linear(2 * d, d, bias=False)   # input injection: [state, e] -> d
        self.core_norm, self.norm = nn.RMSNorm(d), nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight              # tied embeddings

    def sample_loops(self, sigma=0.5):
        # Log-normal Poisson, as in Huginn: mostly near the mean, with a heavy tail.
        tau = torch.normal(math.log(self.mean_loops) - sigma**2 / 2, sigma, ())
        return max(1, int(torch.poisson(tau.exp())))

    def step(self, s, e, cos, sin):
        x = self.inject(torch.cat([s, e], dim=-1))
        for b in self.core:
            x = b(x, cos, sin)
        return self.core_norm(x)

    def logits(self, s, cos, sin):
        for b in self.coda:
            s = b(s, cos, sin)
        return self.head(self.norm(s))

    def forward(self, idx, loops=None):
        cos, sin = rope_tables(idx.shape[1], self.hd, device=idx.device)
        e = self.emb(idx)
        for b in self.prelude:
            e = b(e, cos, sin)
        r = loops or (self.sample_loops() if self.training else self.mean_loops)
        s = torch.randn_like(e) * 0.02 if self.training else torch.zeros_like(e)
        n_free = max(0, r - self.k) if self.training else 0
        with torch.no_grad():                            # truncated backprop through depth
            for _ in range(n_free):
                s = self.step(s, e, cos, sin)
        for _ in range(r - n_free):
            s = self.step(s, e, cos, sin)
        return self.logits(s, cos, sin)

    @torch.no_grad()
    def adaptive(self, idx, max_loops=64, tol=5e-4):
        """Loop until the next-token distribution stops changing between passes."""
        cos, sin = rope_tables(idx.shape[1], self.hd, device=idx.device)
        e = self.emb(idx)
        for b in self.prelude:
            e = b(e, cos, sin)
        s, prev = torch.zeros_like(e), None
        for r in range(1, max_loops + 1):
            s = self.step(s, e, cos, sin)
            logp = self.logits(s, cos, sin)[:, -1].log_softmax(-1)
            if prev is not None and F.kl_div(prev, logp, log_target=True,
                                             reduction="batchmean") < tol:
                break
            prev = logp
        return logp, r
```

For clarity, `adaptive` recomputes the whole sequence and exits for the whole batch at once; a production version exits per token and works with the KV cache. Checks to run on any looped model: gradients reach the prelude even when early passes run without gradients; loss at r = 1 is worse than at the training mean; and loss stays flat, not rising, at 2–4× the training mean. If it rises, the loop is unstable and longer test-time loops will hurt.

**Experiments to run.**

1. **Equal parameters.** A 4-block core looped 4 times against 4 distinct blocks. Measure the result and count the four core applications separately from fixed overhead.
2. **Equal FLOPs.** The same looped model against 16 distinct blocks. Expect the dense model to win on loss; measure whether the gap closes on reasoning tasks (multi-digit arithmetic, variable tracking, graph search) and widens on knowledge tasks, as the "loops for reasoning, parameters for knowledge" hypothesis predicts.
3. **Test-time loop scaling.** Train with a mean of 8 and evaluate at 1–32 loops. Plot accuracy against inference FLOPs and compare with written chain-of-thought on the same tasks (16.10).
4. **Exit rules.** Fixed r against a KL threshold against a learned gate, measured as accuracy per inference FLOP.
5. **Retrofitting.** Tie the layers of a trained dense model into a loop (average the tied layers' weights), add a LoRA per pass, and measure how much continued training recovers the original loss.

### 16.9 Objectives: what the model predicts

- **Multi-token prediction (MTP).** Extra heads, or small extra blocks, predict tokens 2, 3, … ahead from the same hidden states ([Gloeckle et al., 2024](https://arxiv.org/abs/2404.19737); DeepSeek-V3 uses one extra depth). It gives a denser training signal, which helps code and reasoning most. Drafting and verification cost work. Measure accepted tokens per verification and net latency.
- **Diffusion language models.** Instead of generating left to right, start from a fully masked sequence and unmask it over a number of denoising steps, predicting many tokens in parallel ([LLaDA, 2025](https://arxiv.org/abs/2502.09992); Mercury and Gemini Diffusion, 2025). They can generate faster and revise earlier tokens. Their quality per training FLOP compared with autoregressive models is still an open question. The block can be the same transformer without the causal mask, so it is a cheap paradigm to try at 100M.
- **Auxiliary losses.** z-loss on the output softmax (Chapter 9.5) and router losses (16.4) are the common ones. Every auxiliary loss needs its coefficient tuned, and should be reported, so others can reproduce the result.

### 16.10 Reasoning models

A reasoning model generates a long chain of intermediate steps before its answer, and may improve with more steps. Measure saturation and regressions. Most of that ability comes from post-training on a strong base model, not from a special architecture. But reasoning changes what the architecture is optimized for: a model that writes 10,000–100,000 tokens of reasoning per answer spends most of its lifetime cost on generation, at long context.

**The training recipe** (DeepSeek-R1, 2025, and the open reproductions that followed):

1. **A strong base**, with plenty of math and code in pre-training and in the anneal (Chapter 11.1). Check initial reward frequency. With no successful samples, this group-relative method has no positive examples to reinforce.
2. **Optional cold start**: supervised fine-tuning on a small set of long, well-formatted reasoning traces.
3. **Reinforcement learning with verifiable rewards (RLVR).** Sample several answers per problem, score each with a checker (an exact-match answer, unit tests passing), and push the model toward answers that scored above the group average. DeepSeek-R1-Zero showed that this alone, from a base model, produces long reasoning chains, self-checking and backtracking.
4. **Distillation** to smaller models: fine-tuning a small model on a large reasoner’s traces works better than running RL on the small model directly (DeepSeek-R1 report).

**GRPO** (group relative policy optimization; DeepSeekMath, 2024) is the most common RL algorithm for this. It needs no value network: for G sampled answers to the same prompt with rewards rᵢ, each answer’s advantage is its reward relative to the group:

```latex
A_i = \frac{r_i - \operatorname{mean}(r_1,\dots,r_G)}{\operatorname{std}(r_1,\dots,r_G)}
```

Every token of answer i shares Aᵢ. The update is PPO’s clipped objective, sometimes with a KL penalty toward the starting model:

```python
def grpo_loss(logp_new, logp_old, rewards, mask, clip=0.2):
    # logp_new, logp_old: (G, T) per-token log-probs of G sampled answers to one prompt
    # rewards: (G,) from a verifier; mask: (G, T), 1 on generated tokens
    from objectives import relative_loss  # code/objectives.py
    return relative_loss(logp_new, logp_old, rewards, mask.bool(), clip)
```

Most of the engineering is outside this function: fast sampling (an inference engine generating G long answers per prompt), reliable verifiers, and curricula of problems that are neither always solved nor never solved. Groups where every answer gets the same reward carry no signal.

**What reasoning asks of an architecture:**

- **A small KV cache.** A model with 48 layers and GQA at 8 K/V heads of 128 caches 2 × 8 × 128 × 48 × 2 bytes ≈ 197 KB per token in bf16, or about 26 GB for one 128K-token trace. Generation speed is bounded by reading that cache for every token. MLA, sliding-window layers and recurrent hybrids (16.2, 16.5) shrink it, which is much of why recent reasoning-oriented models adopt them.
- **Cheap tokens.** Very sparse MoE (16.3) lowers the cost of every generated token. Multi-token prediction (16.9) enables speculative decoding.
- **Long context**, in training and evaluation (16.6), at the lengths the traces actually reach.
- **Efficient tokens for math and code** (Chapter 15): digit handling and whitespace runs decide how long a trace is.

**Reasoning in hidden states instead of tokens.** Token-by-token reasoning is expensive and limited to what can be written as text. Several architectures try to reason in the network instead: feeding the last hidden state back as the next input instead of a sampled token (Coconut, 2024); looping a recurrent block more times on harder problems (recurrent depth, 2025; 16.8); or inserting learned “pause” tokens that buy extra computation. Whether any of them matches written reasoning at scale is an open question, and a good research target, because it is testable at small scale.

**Reasoning experiments at small scale.** Reasoning from RL needs a base model that can already partly solve the task, so a small model pre-trained on narrow data (fiction, say) will not reason. Practical starting points:

- RLVR on synthetic, automatically checkable tasks (multi-digit arithmetic, Countdown-style number puzzles, sorting, small logic puzzles), starting from a 0.5–3B base model. Open reproductions of R1-Zero-style training on Countdown use models of this size.
- Measure **accuracy against reasoning tokens generated**, the test-time scaling curve, rather than a single accuracy number.
- Compare architectures (dense vs. MoE, attention vs. hybrid, token vs. latent reasoning) at **equal inference FLOPs per solved problem**, which is what reasoning models are judged on.

### 16.11 How to compare architectures fairly

Most claimed architecture wins disappear under a fair comparison. The rules:

1. **Start from a strong baseline**: the modern dense block of Chapter 5 (RMSNorm, RoPE, SwiGLU, QK-norm), tuned. A win over GPT-2 is not a win.
2. **Match compute, and report parameters.** Compare at equal training FLOPs. For MoE, report active and total parameters. Then, separately, compare inference cost at equal quality.
3. **Tune each candidate’s learning rate**, or use μP (16.7). One shared learning rate favors whichever design it happened to suit.
4. **Fit curves, not points.** Run three or more sizes per design and compare the fitted loss-versus-compute curves (Chapter 6.6). Designs that win at 30M often lose at 300M, and the reverse.
5. **Use the same data, tokenizer and order**, and report loss in bits per byte (Chapter 15.7).
6. **Measure what the design claims to improve**: long-context recall for sub-quadratic models, throughput and memory for MoE and KV-cache variants, accuracy per reasoning token for reasoning designs.
7. **Run at least two seeds** at the smallest size, to know how large a difference has to be before it counts.

### 16.12 What to explore, in order

| Direction | What it buys | What it costs | Maturity | First experiment |
| --- | --- | --- | --- | --- |
| Mixture-of-experts | Lower loss at equal compute | Memory, communication, balancing | Mainstream | Dense vs. 8-expert top-2 vs. fine-grained, equal active FLOPs |
| GQA / MLA | Smaller KV cache, cheaper inference | Small quality risk (GQA); complexity (MLA) | Mainstream (GQA), established (MLA) | Cache size and loss at 100–300M |
| Local/global attention | Smaller cache, still linear in global layers | Recall over long range | Established | 5:1 local:global vs. all-global, with a long-context recall test |
| Recurrent hybrids | Fixed recurrent state, smaller attention cache | Recall, kernel availability | Fast-moving | 3:1 DeltaNet or Mamba to attention vs. dense; loss and recall |
| Multi-token prediction | Denser signal; speculative decoding | Extra heads, a loss weight | Established | One extra depth head vs. none, on code and math loss |
| Stability changes (sandwich norm, gating, soft-capping) | Higher usable LR, fewer spikes | Little | Established | LR sweep with and without |
| Looped and adaptive depth (16.8) | Depth without parameters; test-time compute | FLOPs per token, stability, KV cache per pass | Research | Looped core vs. distinct blocks at equal params and at equal FLOPs |
| Latent reasoning | Reasoning without long token traces | Unproven at scale | Research | Arithmetic tasks: accuracy vs. inference FLOPs |
| Diffusion LMs | Parallel generation, revision | Quality per FLOP unproven | Research | Masked-diffusion objective vs. autoregressive, same block, 100M |
| Tokenizer-free models | No fixed tokenizer (Chapter 15.9) | Longer sequences, new machinery | Research | Byte-level with patching vs. BPE at equal FLOPs, in bits per byte |

The pipeline in Chapter 14.5 applies to every row: prototype at 10–50M, fit a scaling curve against the dense baseline, and only then pay for scale.

### Exercises

1. Compare a dense model with an 8-expert top-2 MoE at equal active FLOPs, at three sizes from 20M to 100M active parameters, and fit both curves (16.4, 16.11).
2. Train models with 1, 2, 4 and 8 KV heads at equal FLOPs and plot loss against KV-cache bytes per token (16.2).
3. Compare a 3:1 recurrent-to-attention hybrid with a dense model on loss and on a multi-key recall test at four context lengths (16.5).
4. Run the five looped-model experiments in 16.8 at 20–50M parameters.
5. Run GRPO (16.10) on a Countdown-style task from a 0.5B open base model, and plot accuracy against reasoning tokens generated.

**Advanced lab** · [23 · Compare architectures with executable references](23-architecture-lab.md)
