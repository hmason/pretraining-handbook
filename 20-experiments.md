# 20 · Design a run that can change your mind

Before ordering accelerators, write a decision your experiment will settle. Suppose a publisher needs both story continuation and executable examples. It can afford one training run and serves a million continuations each month. The candidate with the lowest average loss can be the wrong purchase.

For an autonomous study, use the [stage-by-stage workflow](agent/INDEX.md). Before revealing the aggregate result, predict what adding code will do to prose loss. Afterward, explain how the protected measure affects the decision even when the average improves.

## 20.1 Specify the decision

Write a contract before inspecting candidates. Here is an illustrative one.

| Field | Example |
|---|---|
| Population | English and Japanese technical stories with embedded Python. Split by series and repository family. |
| Primary measure | Sum of negative log probabilities in bits divided by scored UTF-8 bytes across a fixed development set |
| Protected measures | At most 0.05 bits/byte regression on either domain. No increase in invalid code on the locked task suite. |
| Operating envelope | 4,096 input tokens, 512 generated, batch 1 interactive and batch 16 offline. Record latency percentiles and cost. |
| Selection | Advance two candidates on development scores. Evaluate one frozen release on the sealed test set. |
| Decision | If uncertainty spans the minimum useful gain, collect more evidence or retain the baseline. |

Attach a configuration with source revisions, data and tokenizer hashes, optimizer, precision, context, seed, sample order, checkpoint selection rule, evaluation harness and budget. List the alternatives that failed. Recording only the winner hides the tuning cost. A second team should be able to predict the first batch and recover the evaluation targets from that record.

## 20.2 A controlled replication of the fiction question

Run [experiment.py](code/experiment.py) following the [lab guide](LABS.md). The original case in §10.1 motivated this smaller study. The new fixture has templated short prose and code with varying identifiers. It teaches experimental control. It cannot estimate how real books respond to repetition.

Hold the tokenizer fixed across four cells. Shuffle 256 generated documents by seed. Sample 3,840 positions from the stream once, or replay its first 1,920 positions twice. A replay may cut a document. Count boundary effects and compare against whole-document replay when generalizing. Use 30 AdamW updates with four 32-token windows per update. Evaluate 40 distinct documents with shared templates. Fit the tokenizer on the training pool, including code even for the prose-only arm. That makes this a study of **model exposure conditional on a common tokenizer**.

![Loss by source and exposure](results/cpu.svg)

Across two seeds, switching from single-exposure prose to the broad mix reduced aggregate loss from 2.313 to 1.625 bits/byte. Code improved from 3.833 to 1.868. Prose deteriorated from 1.084 to 1.429. The example contract rejects this model. A better next experiment reduces code share and measures the resulting trade-off.

For composition c let R(c) = loss(c, twice) − loss(c, once). Compute R(broad) − R(prose) to estimate how much repetition's effect changes with composition. Here both differences are small. Inspect [individual runs](results/cpu.jsonl) before interpreting the sign. Shared templates, two seeds, and partial documents make a general repetition claim unjustified.

**Try a decision under a protected limit.** The [valuation recipe](agent/recipes/valuation.json) runs a shorter two-arm replacement experiment. Its 12 updates and source selection differ from the four-cell experiment above. Use the [recorded decision](agent/research/valuation/REPORT.md) to check whether a lower mean alone would have chosen the wrong candidate.

## 20.3 Measure uncertainty at the right level

A thousand adjacent tokens from the same book are correlated. For two models, store one pair of total bit counts and a common byte count per independent group. Draw the **same** group indices for both. Recompute the ratio on every draw so long books receive the intended weight.

```python
import numpy as np

def paired_interval(bits_a, bits_b, sizes, seed=0, draws=2000):
    delta = np.asarray(bits_a) - np.asarray(bits_b)
    sizes = np.asarray(sizes)
    assert delta.shape == sizes.shape and (sizes > 0).all()
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        i = rng.integers(len(delta), size=len(delta))
        samples.append(delta[i].sum() / sizes[i].sum())
    return delta.sum()/sizes.sum(), np.quantile(samples, [.025, .975])
```

This interval conditions on trained weights. Repeat training to estimate seed variation. Stratify sampling by language if the deployment mixture fixes those proportions. A document-weighted mean answers a different question from a byte-weighted ratio. Keep both if short requests dominate traffic.

## 20.4 Find the compute frontier

Chapter 6 fits one training policy. To choose the policy, set C to 1.2 × 10¹⁸ FLOPs and use D = C/(6N) for a first grid.

| Parameters | Tokens | Tokens/parameter |
|---:|---:|---:|
| 50M | 4B | 80 |
| 100M | 2B | 20 |
| 200M | 1B | 5 |

Repeat at several budgets, sweeping learning rate with equal tuning allowance. Recompute D using attention, actual rounded dimensions, vocabulary projections and repeated blocks. At each budget take the best validation point and its neighbors. Fit a quadratic locally in log N only when curvature is positive and the minimum is bracketed. A boundary winner calls for a wider grid. Fit log optimal N against log C. Hold the largest budget out, predict its winner and report regret, the observed excess loss of your proposed choice. Repeat with a deployment budget by adding forecast prefill and decode costs to training cost.

**Exercise.** Reweight the two measured slices by deployment bytes. Find the fraction of code at which the two single-exposure arms tie. Using the rounded table gives approximately 15%. Explain why that tie still fails the protected prose criterion.
