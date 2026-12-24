# 23 · Compare architectures with executable references

A proposed replacement for attention should answer three separate questions. Does it compute the intended function? Can it learn the target distribution? Does it reduce the cost that matters on the deployment machine? Each question needs a different experiment.

[architectures.py](code/architectures.py) contains small mathematical references. The common driver uses learned positions, shared LayerNorm, a two-stage decoder and an untied output. It differs from both the historical GPT-2 run and the Chapter 5 RoPE implementation. Each family changes a mechanism while keeping the training loop, sample order and evaluation fixed.

## 23.1 Express attention two ways

For a query matrix Q and keys K of head width h, form S = QKᵀ/√h. Mask forbidden scores with negative infinity **before** normalizing rows. The output is softmax(S)V. A row with no allowed key needs an explicit policy. Include self for ordinary causal attention. In cached decoding the current query at local index i after P prefix tokens can see keys j ≤ P+i. A square lower triangle with the wrong offset silently hides the prefix.

The reference computes the matrix directly. The other path calls scaled dot product attention. [checks.py](code/checks.py) compares outputs and gradients with respect to inputs and parameters. Perturb a future suffix as an independent causality test. Agreement between two implementations can preserve a shared masking bug.

| Mode | Change | Expected decoding state per layer at sequence length T |
|---|---|---|
| dense | Four query and four KV heads | 8Th values |
| gqa, mqa | Two or one KV heads | 4Th or 2Th values before expansion |
| window | Eight-position local layer followed by global | 8h min(T,8) for local, 8Th for global |
| sparse | Recent positions and every eighth anchor | Local plus growing anchors |
| latent | One h-dimensional latent shared across heads | Th in the simplified variant |

The code expands shared heads and builds dense masks for clarity. Those operations can erase speed and memory gains. To claim acceleration, keep compact KV tensors through the attention kernel, implement eviction for local layers, and profile live allocations and bytes read. For block sparsity group positions into tiles and skip all-forbidden tiles. A dense array containing zeros still costs memory.

## 23.2 Absorb the latent projections

Write zᵢ = Wᶜxᵢ, kᵢ = Wᵏzᵢ and vᵢ = Wᵛzᵢ per head. Then qᵀkᵢ = ((Wᵏ)ᵀq)ᵀzᵢ. Project the query once. After computing weights aᵢ, move Wᵛ outside the sum, giving WᵛΣᵢaᵢzᵢ. Cache z instead of the reconstructed keys and values. Preserve the original score scaling when latent and head widths differ.

The lab uses equal head and latent widths, learned absolute positions and no separate rotary branch. A position-dependent rotation on each reconstructed key cannot generally commute through the shared projection. The [DeepSeek-V3 report](https://arxiv.org/abs/2412.19437) motivates the separate positional component discussed in §16.2. Add that component to both paths and test equality at nonzero prefix offsets.

## 23.3 Route tokens, then account for the traffic

Compute probabilities in FP32 and select k experts. Store triples (expert, token, slot), group by expert, apply each MLP and scatter the weighted outputs back to their original token positions. A dense oracle evaluates all experts and assigns zero weights outside the selected set. Compare both outputs and gradients. For top-1, retain the selected full-softmax probability. A single probability normalized by itself contributes no useful task gradient. Check that gradient with auxiliary losses disabled.

The lab uses four experts and two selections. Each expert has half the baseline hidden width. Active hidden width approximately matches dense while memory increases. Measure actual routed counts, maximum/mean load, zero-count experts, entropy and the norm of task and balance gradients separately.

At 4,096 tokens, eight experts and top-2, uniform load is 1,024 assignments per expert. A capacity factor of 1.25 permits 1,280. An expert receiving 1,500 needs a policy for 220 assignments. Compare dropping, rerouting and variable-sized grouped multiplication. With expert parallelism, dispatch and return each move about Nkdb bytes before locality savings for N tokens and b bytes per element. Measure the slowest rank, including return traffic. Counts alone miss network skew.

## 23.4 Carry state across chunks

A selective diagonal recurrence uses input-dependent gate g and drive u.

```text
sᵢ = (1−gᵢ) ⊙ sᵢ₋₁ + gᵢ ⊙ uᵢ
yᵢ = qᵢ ⊙ sᵢ
```

Compress a chunk into a pair (A,B) mapping incoming state to A⊙s+B. Applying chunk 1 then 2 gives (A₂⊙A₁, A₂⊙B₁+B₂). Composition is associative. This is why a parallel prefix scan can recover boundary states. Near-one gates erase old memory. Long products of small factors can underflow. Compare against an FP32 serial oracle at increasing lengths. This teaching recurrence omits convolution and richer state dynamics in [Mamba](https://arxiv.org/abs/2312.00752).

The delta variant stores a matrix S. Read the existing value kᵀS for a unit key. Form e = v − kᵀS. Update S ← S + k(g⊙e)ᵀ and read qᵀS. At unit gate the new value for this key is exactly v. A nonorthogonal second key can overwrite part of the first. Test recall with increasing numbers of distractors. The serial code carries d² state values and does O(d²) work per position. Chunk tests pass the state across the cut without detaching it. Reset at true document boundaries.

The hybrid follows one delta block with global attention. It retains an unbounded KV component. A looped block instead reuses weights across depth. Count every application, retain separate per-pass cache semantics and record the distribution of exits. For adaptive depth, rerun with fixed initial state and compare equal wall-clock and equal quality. A small change in a probability distribution need not mean the answer is correct.

## 23.5 Interpret the measured ladder

From [64 CPU runs](results/cpu.md), lower bits per byte is better.

| Variant | Width 32 | Width 64 | Width 64 training seconds |
|---|---:|---:|---:|
| Dense | 1.617 | 0.805 | 0.171 |
| GQA | 1.666 | 0.760 | 0.169 |
| Routed | 1.590 | 0.783 | 0.330 |
| Delta | 1.537 | 0.770 | 0.952 |
| Hybrid | 1.588 | 0.778 | 0.554 |

GQA switches sides relative to dense across widths. Delta at width 64 improves the observed loss but spends over five times the training time in this implementation. This illustrates why a decision needs a budget. The experiment fixes positions and updates. Shapes, parameter counts, implementation maturity and compute vary. CPU timing on a small loop predicts little about a fused accelerator implementation. For advancement require tuned rates, comparable FLOPs, independent seeds, a second dataset and a real serving profile.

## 23.6 Change the conditioning or objective

Run [objectives.py](code/objectives.py). Its encoder sees the source bidirectionally, its decoder sees only the shifted prefix, and cross-attention reads the source. Cache source projections when many continuations share one input. For span corruption remove selected spans, replace them with ordered sentinels, and predict the removed material in sentinel order. Assert reconstruction before training.

The lexical retriever gives a deterministic baseline. Freeze an index snapshot, exclude targets and record retrieved IDs. Measure evidence recall, then answer quality with retrieved, oracle and shuffled passages. If oracle context helps but retrieved context hurts, work on retrieval first. For the visual variant flatten patches, project them to model width and prepend them to source embeddings. Halving patch side length quadruples token count at fixed resolution. Evaluate with images shuffled and with text cues removed.

The multi-token function assigns head j the target i+j. Mask positions crossing document boundaries. Its additional projections cost training work. Drafts require target verification during decoding. The denoising function chooses a mask rate t and weights masked losses by 1/t so a rare mask receives proportionate weight. It uses a bidirectional encoder. At inference compare successive unmasking schedules, calls per answer and length assumptions. Report common task metrics when likelihoods are incomparable.

**Exercise.** Extend the sparse mask with a global first block. Derive its surviving cache size, test all future-token perturbations and compare a dense reference with the optimized path. Submit an example where the implementation matches logits but fails its memory goal.
