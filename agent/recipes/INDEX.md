# Recipes and project choices

Use [the command guide](../operations.md) for preflight, inputs, decisions and recovery. The five JSON files below are runnable CPU comparisons. Each has an explicit budget, a working prediction and a rival. The runs use short generated prose and Python, and the held-out documents share the training templates.

| Study | Config | Fits × steps | What changed our understanding |
|---|---|---:|---|
| Unused vocabulary rows | [masking](masking.json) | 12 × 30 | [Masking helped but did not erase the advantage](../research/masking.md) |
| Tokenizer search | [tokenizer](tokenizer.json) | 6 × 30 | [384 entries won at fixed shape](../research/tokenizer/REPORT.md). Test a fixed text budget separately. |
| Marginal data value | [valuation](valuation.json) | 4 × 12 | [Adding code improved the mean but exceeded the prose limit](../research/valuation/REPORT.md). |
| Attention | [architecture](architecture.json) | 4 × 30 | [GQA stayed within the predicted 0.1 BPB](../research/architecture/REPORT.md). It failed the stronger requirement of a quality gain. |
| Shared weights | [composition](composition.json) | 4 × 8 | [Weight sharing saved storage and lost quality](../research/composition/REPORT.md). Execution depth stayed fixed. |

## From a prototype to a larger study

The following project briefs are design starting points. Only the measurements explicitly linked above or in the book are available. In particular, the proposed large models have no tested training configuration here. Use a pilot to measure throughput, verify actual parameter count and replace the planning estimate before scheduling time.

| Project | Smallest meaningful comparison | What would justify advancement? |
|---|---|---|
| 1M toy | [Reference trainer](../../LABS.md), choose a small width and count the rounded projections | Correct shifts, causal test, overfit and resume |
| 10M architecture lab | [Mixer reference](../../23-architecture-lab.md) against dense at two widths | Stable gradients and better loss or cost on the target workload |
| 50M tokenizer comparison | [Candidate search](tokenizer.json) then native heads on identical text | Same target bytes, protected slices and stable serving IDs |
| 100M general model | [Corpus pipeline](../../21-corpus-engineering.md), then a controlled mixture sweep | Improvement over random retention on unseen source families |
| 155M fiction specialist | [Historical baseline](../../06-scaling-laws-and-sizing-the-run.md) with a comparable authorized corpus | Improved continuation and blind preference on held-out books |
| 337M fiction model | [Repetition study](../../20-experiments.md) with composition crossed against exposure | Report the interaction and book-level uncertainty before attributing gains |
| 500M hybrid | Delta plus periodic attention against full attention | Recall under distractors and throughput with an optimized kernel |
| 1B dense | [Scale ladder](../../06-scaling-laws-and-sizing-the-run.md) with an unseen budget | Forecast holds, data budget adequate, restore demonstrated |
| 1B active MoE | [Expert oracle](../../16-architectures-to-explore.md) then distributed routing | Balanced assignments, total-state fit and quality gain per billed hour |
| Long context | Score identical suffixes under truncation, shuffle and full history | Gains on real distant evidence without short-context regression |
| Code specialist | Split repository families, compare infilling and continuation | Hidden tests in isolation and valid termination |
| Math reasoner | [Verifier lab](../../26-post-training.md) with unseen problem families | Selection accuracy improves at fixed total rollout cost |
| Assistant | Same prompt families with SFT, then a preference branch | Blind preference gains after controlling length and order |
| Tool user | Resettable synthetic environment with denied and failed actions | Correct final states, authorized actions and bounded retries |
| Multimodal | [Patch reference](../../code/objectives.py), then paired versus shuffled images | Accuracy requires the intended evidence and generalizes to unseen images |

For dense sizing, a nominal 100M parameters at 20 tokens per parameter means 2B tokens and about 1.2 × 10¹⁸ FLOPs. At 30 TFLOP/s that is about 11.1 hours before attention corrections, evaluation and recovery. Derive the same figures for the proposed size and compare them with measured throughput. For sparse, looped and hybrid blocks count actual applications and state separately.
