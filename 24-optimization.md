# 24 · Optimization and numerical stability

A training loss spike is a symptom. Start by finding the first tensor whose behavior changes, then replay that step. A learning-rate reduction that hides a damaged batch teaches little about the cause.

## 24.1 Understand the actual update

For gradient g, parameters θ and decay λ, AdamW keeps moving averages of the gradient and its elementwise square. Count t from one.

```text
m ← β₁m + (1−β₁)g
v ← β₂v + (1−β₂)g²
u = [m/(1−β₁ᵗ)] / [sqrt(v/(1−β₂ᵗ)) + ε]
θ ← (1−ηλ)θ − ηu
```

At the first update with negligible ε, u approaches sign(g). Large raw gradient norm does not directly predict a large adaptive update. Decay acts outside the adaptive denominator. If the schedule changes, cumulative shrinkage changes through the product of (1−ηₜλ). Record that product when comparing long runs.

For each layer log RMS of activations, pre-clip gradient norm and the measured ratio ‖θ_after−θ_before‖/max(‖θ_before‖,ε). For zero-initialized parameters record absolute change. A global ratio can bury a small exploding projection. For attention, sample the maximum score, entropy and fraction of rows assigning over 99% to a single key by layer and position. A causal first position always has entropy zero. Compare identical eligible-key counts.

## 24.2 Compare optimizers without giving one the best learning rate

For a matrix momentum estimate M with reduced SVD UΣVᵀ, the polar direction UVᵀ makes nonzero singular directions more uniform. Muon approximates an orthogonalized update through matrix iterations. Rectangular shapes, iteration count and scale conventions matter. Keep vectors and lookup tables on AdamW. Define a single owner for a tied embedding.

[optimization.py](code/optimization.py) compares AdamW with Muon on block matrices, with the same AdamW for embeddings, output, norms and biases. It clips the combined gradient once and measures first and last update ratios. Each optimizer receives seven rates and two seeds on the same 30 updates. Read the [28 trials](results/optimizer.jsonl).

| Policy | Best observed matrix LR | Seed 11 BPB | Seed 22 BPB | Mean |
|---|---:|---:|---:|---:|
| AdamW | 0.048 | 1.0912 | 1.0846 | 1.0879 |
| Muon | 0.16 | 1.1189 | 1.0548 | 1.0869 |

The initial three rates favored Muon. Both curves were still improving at their upper boundaries. Extending the grid bracketed a minimum for each. The remaining difference is smaller than the observed seed variation. The development set selected the rates, so this table cannot estimate the winner's test advantage. These high rates belong to a tiny templated task. For a scale-up compare multiple budgets, tune decay and momentum separately and include optimizer communication and state memory.

## 24.3 Transfer across width

In a proxy test sweep widths 256, 512 and 1,024 with fixed depth and batch. Define which dimensions grow. Doubling head count at constant head width has different implications for attention scaling than doubling head width. Distinguish input-like, hidden and readout tensors by how many dimensions grow. For a hidden matrix with fan-in doubled, halving the Adam step scale and dividing initialization standard deviation by √2 is a candidate under the conventions of §7.4. Verify it with a coordinate check.

A tied embedding receives both lookup and readout gradients. Scaling its entire learning rate changes both uses. Apply an explicit readout multiplier in the forward pass if that is the intended parameterization, then verify logits, activation RMS and change in activations after one and ten updates across widths. Sweep rates at all three widths to test transfer before relying on a single proxy. See [Tensor Programs V](https://arxiv.org/abs/2203.03466).

## 24.4 Numerical experiments and incident response

Begin with FP32 on one frozen batch. Compare autocast, fused attention and reduced-precision matrix kernels one change at a time. Check outputs, gradients, optimizer updates and a short trajectory. For small reference tensors use absolute plus relative tolerances and report the largest outlier. Near zero, relative error alone is unstable.

| Operation | Instrument | Intervention to test |
|---|---|---|
| QK product | Score percentiles and softmax entropy | Normalize Q and K or adjust initialization |
| Vocabulary reduction | Maximum logit and log-sum-exp | FP32 reduction, then tune z-loss separately |
| Expert routing | Assignment disagreement under replay | FP32 projection and selection |
| FP8 projection | Maximum magnitude, scale, saturation and zeros per tensor or block | Vary scale granularity, keep sensitive operations in higher precision |
| Gradient accumulation | Valid labels, summation dtype and clip fraction | Sum in higher precision and normalize once over the global count |

Save scaling histories with checkpoints when future quantization depends on past maxima. Separate kernel throughput from end-to-end useful throughput. A faster matmul can expose a communication bottleneck.

**Exercise.** At a spike, preserve batch IDs and the last good checkpoint. Replay the suspect batch and a control batch from identical states under production precision and FP32. A failure tied to a batch across precisions calls for inspecting its tokens and masks. A failure that disappears in FP32 calls for tracing the first divergent operation. If replay fails only on one device, compare device health and collectives before changing the model.
