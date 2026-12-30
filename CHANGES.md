# Revision notes · 23 December 2026

The [original review](REVIEW.md) describes the earlier edition. The current source of truth for running the examples is [LABS.md](LABS.md).

| Review finding | Revision | Verification |
|---|---|---|
| The fiction experiment conflated source and repetition | §§3.6, 10.1 and [20](20-experiments.md) report matched observations and a separate four-cell experiment | Historical checkpoints, sampler reconstruction and two synthetic seeds |
| Leak threshold and controls were ambiguous | §§3.5 and [21](21-corpus-engineering.md) document the eight-hit rule, stride and separate span detector | Offset regression, contamination fixtures and shard corruption check |
| Ordinary text could emit a control ID | §§4.2–4.4, 11.3 and [22](22-tokenizer-engineering.md) use the ordinary encoder | Literal delimiters in raw and exported backends |
| Sampled bits per byte could compare different target text | §10.2 separates trend estimates from exact target scoring | Uniform-model identity and three vocabularies under two protocols |
| Top-1 normalization erased the task gradient | §16.4 and [23](23-architecture-lab.md) retain the chosen probability and move projection into FP32 | Task-only gradient and dense dispatch oracle |
| Resume accepted missing hashes and could skip an intentional stop | Trainer validates manifests, vocabulary, controls and stream digests, and saves at an explicit stop | CPU bit equality after non-interval interruptions and tests for altered files |
| Scaling and hardware rules were overstated | §§6.6, 8.2 and Chapters 12–14 distinguish a fixed-ratio fit, a budget sweep and dated scenarios | Arithmetic examples and [optimizer sweep](results/optimizer.jsonl) |
| Distributed recovery and release needed worked examples | Chapters [25](25-distributed-training.md)–[27](27-release.md) add a failure exercise, objective checks and release criteria | Offline recovery, rank arithmetic, conditional model, policy updates and FP32 export round trip |

## Compatibility

Keep old checkpoints with their original code and tokenizer. The new companion scripts require the verified data schema in [corpus.py](code/corpus.py). No historical training data or checkpoints were rewritten. The separate external edition linked by the original README has not been updated.

## What remains experimental

The CPU reference operators prioritize legibility. Dense masks, explicit KV expansion and serial recurrent scans do not implement production sparse, latent or recurrent accelerator kernels. Original literature examples and hardware projections require independent replication. The multiprocess job could not start in this workspace because the environment denied socket creation. The offline recovery example checks interruption and repartitioning without a live collective. MLX, GPU clusters, large-model post-training and production serving are teaching exercises.

## 24 December 2026 · Autonomous research edition

- [Task directory](agent/modules.md) and [machine-readable capabilities](agent/capabilities.json) with 15 repository-local skills.
- [Study runner](agent/operations.md) with preflight, local data audit and cleaning, paired comparisons, budget limits, deliberate rejection of incomplete studies, decision summaries and recovery between fits.
- [Five CPU studies](agent/recipes/INDEX.md) covering 30 proxy fits plus a same-conditions replay. The [tokenizer follow-up](agent/research/masking.md) adds two fresh seeds to the original pair.
- [Diagnostics](agent/diagnostics.json), [compatibility records](agent/compatibility.json) and [research strategy](agent/research/INDEX.md) with explicit limits on what the evidence supports.
- Tiny now accepts an ordered mixer stack, repeated depth, gated and expert feed-forward layers, RMSNorm and an optional valid-vocabulary mask. The earlier 64 comparisons reproduced apart from time.

## 30 December 2026 · Release cost lab

- [§27.5](27-release.md#275-when-higher-accuracy-costs-more) replays a base calendar classifier and its LoRA adapter on the same 24 synthetic messages. Sending every message to review costs less than both at the default price of a missed review. A hard limit on missed reviews rules out both classifiers.
- [release_cost.py](code/release_cost.py) reads the [paired predictions](results/calendar.csv) with the standard library and reports every policy tied at the lowest cost. [Regression checks](code/release_cost_checks.py) cover the recorded counts, invalid labels and costs, and each break-even point.
- The 48 recorded predictions reproduced from the original checkpoint and saved adapter. The costs are illustrative. The synthetic test set cannot estimate live error rates.
