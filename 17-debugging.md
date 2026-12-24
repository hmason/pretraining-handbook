## Chapter 17 — Debugging a training run

Most training bugs are silent: the loss still falls, just not as far as it should. You find them by knowing what the numbers should be, by running checks that fail loudly before a long run, and by comparing against a known-good reference. The reference implementation's self-test (Appendix F) runs seven of the checks below in a few seconds on a CPU; run the same checks on any model you write.

### 17.1 Numbers you should expect

| Quantity | Expected | If not |
| --- | --- | --- |
| Loss at step 0 | ln V (10.40 for V = 32,768), within \~0.3 | Far above: logits too large (init, missing scaling). Far below: targets leak into inputs |
| Loss after the first few hundred updates | Well below ln V; roughly the unigram entropy of the data (\~7–8 nats for English BPE) within the first 1% of training | Stuck near ln V: LR far too low, gradients not reaching weights, or a broken optimizer step |
| Gradient norm | Large in the first steps, then settling below the clip value | Always at the clip value: LR too high. Near zero: dead or detached parameters |
| Loss vs. a scaling curve | On your fitted curve (Chapter 6.6) | Outside the held-out prediction range, check the recipe and fit assumptions |
| Train vs. validation loss | Nearly equal in single-pass pre-training | Validation much lower: validation overlaps training, or is easier. Much higher: repeated data being memorized |
| Tokens/s | Flat across the run | Drifting down: throttling, disk, or a growing Python structure |

### 17.2 Checks to run before every long run

1. **Overfit one batch.** Train on a single fixed batch for a few hundred steps; the loss must go to near zero. First rule out conflicting targets for identical prefixes and insufficient capacity.
2. **Decode a batch.** Turn the first batch's input ids back into text with the tokenizer and read it. Check that the targets are the inputs shifted by exactly one, and that the end-of-document token appears where documents end.
3. **No causal leak.** Change one input token and check that the logits at all earlier positions are unchanged. A model that can see the future trains to an implausibly low loss and generates garbage. Removing the causal mask from the reference model makes the check below return 0.04 instead of 0.0.
4. **Parameter count from the formula** (Chapter 5.2) equals the model's count. A mismatch means a layer is missing, duplicated or the wrong size; tied weights counted twice show up here too.
5. **Exact resume.** Train k updates, stop, resume to 2k, and compare with 2k straight: weights bit-identical on CPU, losses matching to float precision on GPU (Chapter 7.7).
6. **Generation with and without the KV cache** gives the same greedy output (Chapter 18.1).
7. **A tiny model on real data learns.** A 5M model for 20M tokens should get well below the unigram entropy. Compare its curve with the same tiny model in a reference implementation.

```python
def causal_leak(model, vocab, T=32, pos=16):
    model.eval()
    x = torch.randint(0, vocab, (1, T), device=next(model.parameters()).device); y = x.clone(); y[0, pos] = (x[0, pos] + 1) % vocab
    with torch.no_grad():
        a, _ = model(x); b, _ = model(y)
    return (a[0, :pos] - b[0, :pos]).abs().max().item()   # must be 0.0
```

### 17.3 The common silent bugs

| Symptom | Likely cause | How to confirm |
| --- | --- | --- |
| Loss implausibly low, generations garbage | Causal mask missing; targets not shifted, or shifted the wrong way | Causal-leak test; decode a batch |
| Loss falls, then plateaus high | LR schedule wrong (decayed too early, warm-up too long); weight decay on norms and embeddings | Plot the LR the optimizer actually used; print the parameter groups |
| Worse than the baseline by a little | Wrong init scaling; RoPE applied to the wrong dimensions or the wrong half-split; norms in the wrong place | Compare against a reference implementation layer by layer on the same input |
| Loss jumps after a resume | Data order restarts from the beginning; optimizer state not restored; LR schedule restarts | Log the first batch's hash and the LR after resume |
| Validation better than training | Validation overlaps training data, or comes from an easier source | Recheck the split and decontamination (Chapter 3.5) |
| Multi-GPU run no better than one GPU | Every rank reads the same data | Log each rank's first batch hash; they must differ |
| Loss does not scale with accumulation | Loss not divided by the accumulation steps; a mean over padding tokens | Compare one update of accumulation 4 with micro-batch × 4 |
| SFT model ignores prompts | Loss computed on prompt tokens; chat template differs between training and inference | Print the mask next to the decoded tokens |
| Checkpoint loads, model is random | State-dict keys prefixed `_orig_mod.` (compiled) or `module.` (DDP) and loaded with `strict=False` | Always load with `strict=True` |
| bf16 run diverges where FP32 does not | Reductions or softmax in bf16; loss computed in bf16 | Keep norms, softmax and loss in FP32 (autocast does this by default) |

### 17.4 Finding the cause of a regression

When a new run is worse than an old one, and both are frozen configs (Chapter 2.4):

1. **Reproduce at small scale.** Find the smallest proxy (model and tokens) where the gap still shows. Most regressions show at 20M parameters and 100M tokens.
2. **Diff the configs and the code.** Every difference is a suspect: the data hash, the tokenizer, the framework version, the commit.
3. **Bisect.** Change half the differences at a time and rerun the proxy. With frozen configs and a fixed seed, proxy runs are deterministic enough that a 0.01-nat difference is real if it holds across two seeds.
4. **Compare activations.** Feed the same batch through the old and the new model and compare each block's output. The first block that differs is where the bug is.

```python
def block_rms(model, x):
    stats = {}
    hooks = [b.register_forward_hook(
        lambda m, i, out, k=k: stats.__setitem__(k, out.float().pow(2).mean().sqrt().item()))
        for k, b in enumerate(model.blocks)]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return stats
```

The same hooks, logged every few hundred updates, show activations growing before a divergence (Chapter 9.5).

### 17.5 NaNs and infinities

- **Find the first one.** `torch.autograd.set_detect_anomaly(True)` on a single failing step names the operation that produced the NaN. It is slow, so only use it to reproduce.
- **Check the inputs**: token ids at or above the vocabulary size index out of the embedding (on GPU this is sometimes a crash, sometimes silent garbage). The preflight check in Chapter 9.1 catches it.
- **Check the logits**: if the largest attention or output logit grows steadily, add QK-norm and z-loss (Chapter 7.8) before it overflows.
- **Error on non-finite gradients** (`error_if_nonfinite=True` in `clip_grad_norm_`) so a NaN stops the run instead of silently corrupting the weights and the next checkpoint.

### 17.6 Performance bugs

When tokens/s is lower than the benchmark (Chapter 8.2) predicts:

- **Profile one step** with `torch.profiler` and look for gaps between kernels: those are the CPU, the data loader or synchronization.
- **Remove synchronizations.** Every `.item()`, `print` of a tensor, or `.cpu()` waits for the GPU. Log every N updates, not every micro-batch.
- **Check `torch.compile`'s graph breaks** with `TORCH_LOGS=graph_breaks`. A break inside the block recompiles or falls back to slow paths.
- **Check the data path**: a memory map on a spinning disk, or tokenization during training, starves the GPU.

### Exercises

1. Introduce each bug in the table in 17.3 into the reference implementation, one at a time, and record what the loss curve and the checks in 17.2 show.
2. Write a checker that compares two models block by block on one batch and reports the first block whose output differs by more than 10⁻⁴.
3. Profile one training step of your model and remove the largest gap between kernels.

**Advanced lab** · [24 · Optimization and numerical stability](24-optimization.md)
