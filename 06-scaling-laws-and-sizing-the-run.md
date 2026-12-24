## Chapter 6 — Scaling laws and sizing the run

Size a run from its compute budget: sustained FLOP/s × time gives C, and C gives the compute-optimal model size and token count. Then check that you have the data, and fit your own scaling curve from small runs before committing to the big one.

### 6.1 The budget equation

A first estimate of training compute C uses active parameters N and tokens D:

```latex
C \approx 6\,N\,D
```

Wall-clock time is C divided by sustained throughput, measured on your machine (Chapter 1.2). The 6ND rule counts only the matrix multiplies of the parameters; attention adds about 12 · L · d · T FLOPs per token on top, which matters at long context: for the 24-layer, d = 1,024 model at T = 1,024 it adds about 15% counting the full square, roughly half as much for ideal causal triangular work. Match the counting convention to the throughput measurement.

> **Reference machine.** Both measured runs sustain about 30 TFLOP/s: 155M at 31,535 tokens/s and 337M at 14,816 tokens/s. Planning figure: 3 × 10¹³ FLOP/s.

### 6.2 Compute-optimal: the Chinchilla rule

Hoffmann et al. (2022) found that, for a fixed compute budget, loss is lowest when tokens grow in proportion to parameters: about **20 tokens per parameter**. Substituting D = 20N gives C = 120N², so

```latex
N_{\text{opt}} \approx \sqrt{C / 120}, \qquad D_{\text{opt}} \approx 20\,N_{\text{opt}}
```

The ratio is approximate. It depends on data, tokenizer and architecture, and estimates from different groups range from about 15 to 40. It is a starting point for planning, which an iso-compute sweep (Chapter 20) can refine.

> **Reference machine.** One week at 30 TFLOP/s is C = 1.8 × 10¹⁹ FLOPs, which gives N ≈ 390M and D ≈ 7.8B tokens.

### 6.3 What a budget buys

At 20 tokens per parameter:

| Model | Tokens | Compute (FLOPs) | At 30 TFLOP/s (one RTX 3090) | At 400 TFLOP/s (one H100) |
| --- | --- | --- | --- | --- |
| 125M | 2.5B | 1.9 × 10¹⁸ | \~17 hours | \~1.3 hours |
| 337M | 6.7B | 1.4 × 10¹⁹ | \~5.3 days | \~9.7 hours |
| 760M | 15B | 6.9 × 10¹⁹ | \~27 days, plus \~30% for activation checkpointing | \~2 days |
| 1.3B | 26B | 2.0 × 10²⁰ | \~78 days, plus checkpointing | \~5.8 days |
| 7B | 140B | 5.9 × 10²¹ | Not practical | \~170 days; use a cluster (13.2) |

Chapter 12.4 gives the same table for a Mac Studio, Chapter 13.2 for rented clusters by dollar, and Chapter 14 compares all three.

> **Reference machine.** The running job is 337M on 6.23B tokens: 18.5 tokens per parameter, 1.26 × 10¹⁹ FLOPs, about 117 hours. As of 23 December it is at update 156,000 of 189,985 (82%) and due to finish on 24 December.

### 6.4 Data runs out too

You need D tokens of acceptable data. When the domain is small, the choices are to repeat data (measure the marginal gain; Chapter 3.6), widen the domain with related or general text, add synthetic data (3.8), or train a smaller model. For a fixed amount of unique data, Muennighoff et al. (2023) give a data-constrained scaling law that values repeated tokens less than fresh ones; use it when repetition goes beyond 2–4 epochs.

> **Reference machine.** The clean fiction pool is 3.1B unique tokens: one Chinchilla-optimal 155M run, or two passes for 337M (Branch A). Branch B added 3.1B tokens of expanded fiction to reach 6.2B with a small Hidden Door repeat. A 760M model would need 15B tokens: about 2.5 passes, or a wider domain.

### 6.5 When to deviate from 20 tokens per parameter

- **Over-train a smaller model** (50–2,000 tokens per parameter) when it will be run a lot after training. Each inference token is cheaper, and loss keeps improving past the Chinchilla point, just less per FLOP. Llama 3 8B trained on about 15T tokens, about 1,900 per parameter. Gadre et al. (2024) show that over-trained models still follow predictable scaling curves.
- **Under-train** only for quick ablations, where you compare options at equal compute, not final quality.
- **Mixture-of-experts:** use active parameters for N in the compute equation, and fit the token ratio yourself (Chapter 16.3).

### 6.6 Fit your own law before the big run

Published coefficients come from other data and tokenizers. Before committing days of compute, train four to six small models spanning 1.5–2 orders of magnitude of compute (for example 10M–150M) at about 20 tokens per parameter, with the same data, tokenizer, schedule shape and validation set as the big run. Fit

```latex
L(C) = E + A\,C^{-\alpha}
```

to their final validation losses and extrapolate to your target C. `code/fit_scaling.py` does the fit with numpy only: for each α on a fine grid, E and A come from linear least squares, and the best α wins. Leave-one-out refits give a spread for the prediction.

```python
import numpy as np

def fit(C, L, alphas=np.linspace(0.005, 0.6, 1200)):
    best = None
    for a in alphas:
        X = np.stack([np.ones_like(C), C ** -a], axis=1)
        (E, A), *_ = np.linalg.lstsq(X, L, rcond=None)
        if E < 0 or A <= 0:
            continue
        err = np.sum((X @ np.array([E, A]) - L) ** 2)
        if best is None or err < best[0]:
            best = (err, E, A, a)
    return best[1:]                                    # E, A, alpha

C = np.array([3e16, 1e17, 3e17, 1e18, 3e18])           # FLOPs of each small run
L = np.array([3.724, 3.549, 3.401, 3.247, 3.134])      # their final validation losses
E, A, alpha = fit(C, L)
print(E + A * 1.26e19 ** -alpha)                       # predicted loss at the target
```

On synthetic points drawn from E = 1.80, A = 40, α = 0.08 with noise of 0.004, the fit recovers E = 1.90 and α = 0.085, but predicts the loss at 1.26 × 10¹⁹ FLOPs as 2.989 against a true 2.986, with a leave-one-out range of 2.957–2.999. This synthetic example illustrates sensitivity. Check a held-out budget and several plausible fit forms before trusting extrapolation. Leave-one-out ranges have no calibrated coverage.

If the big run's loss lands well off the curve, suspect a bug before bad luck (Chapter 17). Fit the curve for every architecture you compare, and compare the curves, not single points (Chapter 16.11).

> **Reference machine.** The 155M run (3.11B tokens, validation loss 3.118) and the two 337M runs share one validation set. They provide about two distinct budgets and change mixture. Use a fixed recipe across more budgets to estimate a scaling law.

### Exercises

1. Compute N_opt and D_opt for one week, one month and one year of your machine's sustained FLOP/s.
2. Train five models from 5M to 80M parameters at 20 tokens per parameter, fit the law, and predict a 300M model's loss. If you can, train the 300M model and compare.
3. Repeat exercise 2 at 5 and 80 tokens per parameter, and plot loss against compute for all three ratios on one chart.

**Advanced lab** · [20 · Design a run that can change your mind](20-experiments.md)
