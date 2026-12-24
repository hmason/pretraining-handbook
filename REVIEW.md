# Engineering review of *Training an LLM from scratch*

**Recommendation — keep the single-GPU handbook as the first course. Build the advanced course around decisions that can change the outcome of a large training run.** The most valuable missing skill is knowing how to tell whether an apparent gain will survive a change in data, model size, hardware or evaluation distribution.

The book's strongest material is the measured fiction case study, the explicit parameter accounting, and the small executable model with causal, resume and cache checks. Chapter 15 already teaches more tokenizer design than the short recipe suggests. Chapter 16 already covers most major decoder families. The largest imbalance is Chapter 3. It gives the entire data pipeline less space than Chapter 15 gives tokenization, even though the book's main empirical result turns on data.

I would spend the next ten units of authoring effort on data (3), tokenizer engineering (2), architecture implementations (2), experimental design and evaluation (1), distributed reliability (1), and a reproducible end-to-end release (1). For a book extending through capable assistants, add a separate part on post-training and deployment.

## 1. Corrections to make before readers build on the examples

### The central experiment needs a more precise conclusion

[§3.6](03-data.md) and [§10.1](10-evaluation-during-pre-training.md) have a real result. Here are matched checkpoints from the two local training logs. Positive differences favor B.

| Update | A, repeated clean pool | B, wider mix | A − B, nats/token |
|---:|---:|---:|---:|
| 5,000 | 3.8201 | 3.7773 | 0.0428 |
| 50,000 | 3.1849 | 3.1414 | 0.0435 |
| 100,000 | 3.0373 | 3.0007 | 0.0366 |
| 156,000 | 2.9030 | 2.8657 | 0.0373 |

**Suggested replacement text**

> At 156,000 updates, the broader mixture reduced loss by 0.0373 nats per token on the fixed validation windows. We observed an advantage by update 5,000. Both copies of the clean pool were sampled from the beginning in A. The comparison changes source composition, unique coverage and repetition together. We cannot assign the gain to any one of them.

The evidence is unusually easy to audit. The project’s `scale/pack_clean_2pass.py` concatenates the clean stream and a reshuffled copy. Its `train.py` shuffles windows over the entire file. The two configured budgets differ by seven updates, so use matched steps and describe the schedules as nearly identical. Reconstruct the first 5,000 updates from the A config as follows.

```python
import numpy as np
n = 6_225_206_288
starts = np.arange((n - 1) // 1024, dtype=np.int64) * 1024
np.random.default_rng(1337).shuffle(starts)
print((starts[:5000 * 4 * 8] >= n // 2).sum())  # 79,711 of 160,000
```

That is 49.8% from the second physical copy. To measure actual repeated exposure, map each sampled span to its source document and offsets and count previously covered bytes. Different window cuts matter.

**Follow-up experiment.** On a smaller budget, cross two source compositions (clean and broad) with two exposure policies (all unique and half unique repeated twice). Choose a budget small enough to support all four cells. Sample within source and length strata, match training tokens, vary the subset and initialization across replicates, and log realized coverage. Report the effect of repetition within each mix and whether that effect changes with mix. Score the same held-out books, resample books for paired uncertainty intervals, and report between-run dispersion separately. Multiple checkpoints of one run share a training history.

### Reproducible defects and mismatches

| Priority and location | Finding | Change and acceptance test |
|---|---|---|
| **P0** · §§4.2–4.4, 11.3, 15.6 | With the printed trainer and `tokenizers` 0.22.2, the literal `abc<\|endofdocument\|>xyz` emits ID 0 and decodes by default as `abcxyz`. The recipe fails its own test. | Separate ordinary text encoding from trusted insertion of control IDs. In my reproduction, setting `tok.encode_special_tokens = True` on the raw-text encoder preserved the literal. Test the IDs as well as the string after reload, export and chat formatting. Merely retaining special tokens during decoding can hide the error. |
| **P0** · §16.4 | The proposed top-1 ablation normalizes its only selected probability to p/p. Away from routing ties the task gradient through that gate vanishes. On a seeded toy input the router gradient norms from mean squared output were 7.2e−10 for k=1 and 0.0042 for k=2. Auxiliary losses can obscure this. | Use a differentiable selected gate for top-1, such as its full-softmax probability. Document the output scale change. Test task-only gradients, then add balancing. Under autocast, casting the router output to float occurs after projection. Disable autocast around the projection and use FP32 operands if FP32 routing is intended. |
| **P0** · §§3.5, 10.5 | The local Branch B packer uses a threshold of eight hits with stride 16 and 32-token probes. The manifest records a maximum of five. The 100 positive controls exercise a separate exact 24-token span search. | Report “zero documents reached eight hits.” Inspect the subthreshold matches before interpreting them. Test each detector independently with varied offsets, lengths, boilerplate and edits. A match alone does not establish benchmark leakage. |
| **P0** · §§10.2, 15.7 and [evaluate](code/ref_gpt.py#L212) | Sampled token loss multiplied by whole-file tokens/byte is a trend estimate. Two tokenizers give different text at evenly spaced token positions. | For final scoring freeze raw document IDs and byte ranges, sum negative log likelihood on those targets, divide by their UTF-8 byte count and ln 2, and specify context, first-token and boundary rules. Verify against a tiny hand-scored corpus. |
| **P0** · §§7.7, 9.1, 13.5 and Appendix F | [identity](code/ref_gpt.py#L243) trusts an optional manifest field. Missing hashes can compare equal. A stop at 30 with default checkpoint interval 250 leaves no checkpoint on a fresh long run. The training entry point never passes rank/world to the loader. | Supply a real preflight verifier and checkpoint on intentional stop. Reject swapped data and tokenizer files. Test a non-interval restart. Distinguish CPU bit equality, identical sample order and numerical tolerance after resharding. |
| **P1** · §§6.2, 6.6 | Fitting loss against compute at fixed D/N cannot estimate optimal D/N. The 155M and two 337M runs supply effectively two compute levels, with changing mixtures. | Sweep multiple N,D pairs at each budget and fit the minima. Hold the largest budget out. Show prediction error, seed spread and sensitivity to fit form. The leave-one-out range in [fit_scaling.py](code/fit_scaling.py) has no guaranteed coverage. See the [Chinchilla study](https://arxiv.org/abs/2203.15556). |
| **P1** · §§8.2, 13.5 | A micro-batch of 6 with accumulation 4 at 1,024 gives 24,576 tokens, versus 32,768 for 8 × 4. SDPA dispatch depends on backend eligibility. Constructing the full model on GPU before sharding can itself exhaust memory. | Compare 4 × 8 against 8 × 4, record the actual kernel and peak allocation, and demonstrate initialization on the meta device followed by sharding and materialization. |
| **P1** · §§15.1, 15.5, 18.4 | NFC can change bytes. The teaching BPE uses ID 0 for a byte. Chapter 4 and the exporter use it for EOD. Independent trainers may assign different IDs and ranks. | Define byte-exact and canonicalized modes. Compare encoders with the same alphabet mapping, rank table and reserved IDs. Have export verify the actual tokenizer hash, vocabulary bounds and role IDs. |
| **P1** · §§16.8–16.12, 18.1 | Looped inference samples fresh initial noise even in eval mode. Global attention layers in a local/global hybrid still grow their cache with sequence length. MTP drafting and verification cost work. | Fix or replicate initial states. Plot memory against length and speed against acceptance rate. Separate uncached dense attention work summed over prefixes, O(n³), from cached attention work, O(n²), for n generated positions and fixed prompt length. |

## 2. Turn data into a sequence of engineering labs

Build a small redistributable corpus containing messy HTML, multilingual prose, code, tables, scientific notation and deliberately duplicated documents. Give readers the expected decisions on a labeled subset. Carry document IDs through every stage so a bad generation can be traced back to the relevant shard.

| New section | What the reader should implement | Evidence to publish |
|---|---|---|
| **Source inventory and extraction** | Retain source, snapshot, rights metadata, raw hash, transformation version and parent ID. Compare two HTML extractors. Detect encoding damage, repeated navigation, PDF columns, OCR artifacts and broken equations. Keep separate raw, deduplication and training views. | Side-by-side examples showing a cleaner that deletes the answer, indentation or minus sign. Track retained bytes and documents by source. |
| **Filtering as a measured classifier** | Label random samples and uncertain cases separately. Calibrate by language and source. Compare a hard threshold with probabilistic sampling by quality bin. Inspect language mixing, short documents and rare formats. | Weighted precision and recall, retained tokens, per-slice loss and worst regressions. Replace the universal top 10–30% recipe with a threshold sweep. |
| **Deduplication at scale** | Work through exact hashes, bottom-k sketches, independent MinHash bands, candidate verification, substring removal and representative choice. Show how A≈B and B≈C can collapse dissimilar A and C. Compare within-snapshot and global removal. | For b independent bands of r rows derive candidate probability 1−(1−sʳ)ᵇ at Jaccard s. Plot empirical recall for the actual sketch. Shared bottom-k fraction is a different statistic. Report bytes removed and CPU, memory and shuffle costs. |
| **Splits and contamination** | Group editions, forks and related documents before assigning development and sealed test sets. Protect existing holdouts during deduplication. Include short questions, solutions, translations, paraphrases and synthetic descendants. | Detector-specific recall by overlap length and precision on reviewed flags. Recompute benchmark scores with flagged items excluded. |
| **Domain recipes** | For code, split by repository family, preserve file paths and dependencies, remove generated/vendor files, scan for secrets and build fill-in-the-middle examples. For math, preserve delimiters and verify worked answers. For multilingual data, audit script, language and dialect separately. | A failing example and a targeted evaluation for each rule. Track the useful examples lost when generic prose filters run on other domains. |
| **Mixtures and synthetic data** | Convert desired token share wᵢ into expected exposures wᵢD/Uᵢ for Uᵢ available tokens. Cap and redistribute, then measure actual counts after packing. Track teacher, prompt family, parent document, verifier and rejection reason. | Compare natural, synthetic replacement and synthetic augmentation under named budgets. Report diversity, verifier false accepts and downstream transfer. |
| **Streaming and packing** | Implement bounded-memory deterministic shards, retries, checksums, document offsets and a resumable sampler. Compare concatenation, best-fit and isolated variable-length packing. Handle position resets and shifted labels explicitly. | Corrupt one shard, interrupt a write and restart. Perturb document A and verify B's logits remain unchanged under isolation. Check that the last token of A never trains against the first token of B under that policy. |

Use [FineWeb](https://arxiv.org/abs/2406.17557) for a worked filtering study and [DataComp-LM](https://arxiv.org/abs/2406.11794) for controlled dataset comparisons. Ask which published choices transfer to the fiction corpus and require a measured answer.

## 3. Make tokenizer development a complete engineering project

Keep the small BPE implementation in [Chapter 15](15-tokenizer-design.md). Follow it with five sections that take a candidate from corpus sampling to deployment.

1. **Sampling and vocabulary allocation.** Specify whether weights are by document, bytes or tokens. With equal byte shares, a language averaging two bytes/token contributes twice as many tokens as one averaging four. Train a pilot, remeasure the mix and adjust. Plot ID frequency by domain, rare-token exposure, unused rows and the share of the parameter budget spent on the head. Separate padded model rows from valid IDs.
2. **Build a fast trainer.** Start from the rescan implementation. Add weighted unique chunks, pair occurrence indexes, local count updates and a priority queue with stale-entry checks. Trace overlapping pairs in `aaaaa`, tie breaks, stopping early and repeated runs with shuffled inputs. Compare merge traces against the reference and measure peak RAM and MB/s.
3. **Implement a genuine alternative.** Work a tiny Unigram example through segmentation lattice, forward-backward counts, pruning and Viterbi decoding. Compare deterministic and sampled segmentation. Contrast with byte BPE, byte fallback and a byte/patch model. Count the computation used to form patches.
4. **Treat the tokenizer as a versioned interface.** Test decomposed accents, joiners, emoji, combining marks, right-to-left scripts, mixed digits, tabs, CRLF, long identifiers, JSON escapes and literal control markers. Decode split UTF-8 sequences incrementally. Demonstrate a merge across a stream chunk or prompt/completion boundary. Require equivalence after serialization and across the training and serving libraries. Include a migration exercise covering appended tokens, initialization, tied weights, optimizer state and regression tests on the old distribution.
5. **Choose the winner with two experiments.** §15.7 compares several finished tokenizers on two small samples. Vocabulary, regex and training mix all vary. The table supports observed compression differences, but cannot identify the cause. Fix two factors and vary one. Try digit grouping, whitespace treatment, vocabulary size and sampling mix in stages.

| Experiment | Hold fixed | Report |
|---|---|---|
| Same material | Ordered training documents and scored text, with a declared truncation policy | Token count, context coverage in bytes, actual FLOPs, bytes/s and bits/byte |
| Same training budget | FLOPs, source distribution, evaluation documents and tuning allowance | Bytes consumed, embedding and output cost, bits/byte by slice, task scores and serving latency |

For both, include arithmetic by digit length, exact code indentation, identifier copying, and translation-pair token ratios. Track median and tail sequence lengths. Decide in advance which regressions would rule a candidate out. Equal text and equal FLOPs generally require different experiments. An exercise should accept a result where the ranking does not reverse.

## 4. Replace the single architecture survey with a comparative laboratory

Keep §16.1 as the map. Use the same training driver, data manifests, logging and reference tests for every family. Each implementation should specify the shapes of its state, the forward equations, training and decoding costs, a slow reference, an optimized path and a known failure case. Compare forward outputs and gradients in FP32 before benchmarking reduced precision.

| Chapter or lab | Build | The question that justifies the experiment |
|---|---|---|
| **Dense transformer and attention** | Derive attention and its masking by hand. Compare MHA, GQA and MQA, then implement MLA with explicit reconstruction and absorbed projections. | At which batch and context does a smaller cache improve latency? Compare measured cache bytes, prefill, decode and quality. |
| **Sparse and long-context attention** | Implement local/global schedules and block-sparse selection. Combine with a staged RoPE extension and long-document sampling. | Does distant evidence improve the same target's likelihood over a truncated or shuffled prefix? A positional loss plateau alone cannot answer this. Include distractors, retrieval, synthesis and short-context regression. |
| **Sparse experts** | Compare dense, shared plus routed experts, capacity-limited and dropless routing. Implement dispatch, inverse permutation and an expert-parallel profile. | Does a gain survive at equal elapsed time? Track task gradients, token loads per rank, overflow, router entropy, communication bytes and slowest-rank time. Use [DeepSeek-V3](https://arxiv.org/abs/2412.19437) as a systems case study. |
| **Recurrent, state-space and hybrid models** | Derive a gated recurrence, implement serial and chunked versions, then compare a selective state-space block, delta-rule update and periodic attention. | Do chunk boundaries or document resets change predictions? Sweep retrieval load, length, state size, throughput and constant-state memory separately from any global KV cache. |
| **Depth and adaptive computation** | Compare distinct layers, shared loops and learned exits. Count forward-only passes separately from passes with gradients. | Does extra depth improve held-out accuracy per millisecond? Report the full exit distribution, prefix cache semantics and worst-case latency. |
| **Architectures beyond causal decoders** | Add an encoder–decoder with cross-attention, span corruption and a retrieval-augmented baseline with a versioned index. Distinguish architecture from objectives such as prefix LM, infilling, MTP and masked diffusion. | For conditional generation, what changes when the source is encoded once? For retrieval, measure evidence recall separately from answer quality. For diffusion, compare denoising steps and task quality at equal latency. |
| **Optional multimodal extension** | Connect a small vision encoder via projected patches or cross-attention. Track image resolution, patch budgets, paired data quality and interleaving. | Can the model solve a grounded task after controlling for text-only shortcuts? Compare with images shuffled or removed. |

**Common scorecard.** Record total and active parameters, executed layer count, FLOPs including attention and auxiliary heads, distinct bytes, peak memory, accelerator-hours, prefill rate, decode latency, held-out bits/byte where likelihoods are comparable, and domain tasks. Report independent seed variation, equal tuning effort and a second scale. For objectives without comparable normalized likelihoods use a shared task metric. Show a case where the preferred model changes with the deployment constraint.

## 5. What else a frontier-model engineer needs

These are the missing connections between the existing chapters, in recommended teaching order.

1. **Model specification and experimental design, before Chapter 1.** Define target tasks, languages, latency, context, deployment volume, allowable data and failure costs. Predeclare a primary metric, protected slices and a minimum worthwhile gain. Separate development scores from a sealed release evaluation. Carry a second, general-purpose case study alongside fiction.
2. **Optimization and numerical stability, after Chapter 7.** Derive AdamW updates, compare a matrix optimizer such as Muon with AdamW under equal tuning, and work through μP for tied embeddings and varying head dimensions. Plot per-layer update/weight ratios, attention entropy and residual RMS. Cover precision of reductions, optimizer state, FP8 scaling and overflow diagnostics. Replay a loss spike on the same batches to distinguish a data outlier from instability.
3. **Distributed training as a working system, expanding Chapters 8 and 13.** Draw a device mesh and map data, tensor, pipeline, context and expert parallelism onto it. Calculate per-rank memory, collective traffic and pipeline bubbles. Count independent data replicas in global batch size. Show why averaging rank-local mean losses is wrong with unequal valid-token counts. Compare one update to a single-process reference, kill a worker during checkpointing, restore the last complete snapshot and verify global sample IDs after resharding.
4. **Evaluation science, expanding Chapter 10.** Version the prompt, template, answer normalization, sampling budget, scorer and benchmark revision. Teach paired intervals, prompt sensitivity, calibration, contamination sensitivity and human agreement. For fiction add blinded continuation preference, entity consistency and verbatim overlap. For agents add held-out environment success, tool cost, repeated-trial reliability and recovery after a failed action. Report regressions even when aggregate loss improves.
5. **Mid-training, post-training and reasoning, expanding Chapters 11 and 16.10.** Remove the preface's universal claim about capability and the few-percent budget. Measure each stage. Compare continued pre-training with replay, instruction tuning, preference optimization and RL with verifiable rewards. Teach reward-model validation, rollouts, policy lag, KL monitoring, length bias, answer masking and verifier exploitation. Test all-equal rewards, empty masks, truncated answers and detached old-policy scores. Compare pass@1, pass@k and total cost per solved task. Use [DeepSeek-R1](https://arxiv.org/abs/2501.12948) as one concrete recipe.
6. **Serving, safety and release, extending Chapter 18.** Benchmark a request distribution with continuous batching, paged caches, prefix reuse, speculative verification and quantization. Report time to first token, inter-token latency, tail latency and cost at a fixed quality floor. Add memorization and privacy audits, misuse and over-refusal evaluations, tool permission boundaries, staged rollout, monitoring and rollback. Validate export with token IDs, logits and cached decoding across runtimes.
7. **Evidence and reproducibility throughout.** Replace Chapter 16's citations from memory with claims linked to paper sections or tables. Tag measurements, projections, published results and hypotheses. Move volatile hardware prices and unfinished run status into dated snapshots. Distinguish the measured GPT-2 model from the RoPE reference in each results table. Generate Appendix F from source. Ship a small runnable dataset, lockfile, configs, tests and plots that do not depend on the author's home directory. [OLMo](https://arxiv.org/abs/2402.00838) is a useful model for publishing intermediate artifacts.

## 6. A practical revision sequence

| Order | Deliverable | Completion criterion |
|---|---|---|
| 1 | Correct the P0 examples and publish a tiny corpus fixture | A clean checkout packs, trains, stops, resumes, scores and exports. The literal-marker, routing-gradient, leakage and boundary tests catch deliberately broken variants. |
| 2 | Publish the four-cell mixture experiment and tokenizer comparison | Readers can trace every plotted number to a manifest and distinguish a composition effect from an exposure effect. |
| 3 | Implement dense/GQA, MoE and one recurrent hybrid in the same harness | Each passes reference tests. A reader can choose a model under both a training budget and a serving constraint. |
| 4 | Add a distributed restart exercise and the post-training capstone | The team can justify a larger run, explain its uncertainty, recover from an interruption and reject a release that fails a protected evaluation. |

**Scope of verification.** I ran the seven CPU checks in [ref_gpt.py](code/ref_gpt.py), reproduced the Chapter 4 literal-marker failure and tested the local workaround, measured the §16.4 router gradients, and checked the project configs, packing logic, manifest, sampler and matched run logs. The self-test's validation stream is drawn from its training stream, so it checks learning mechanics only. I did not retrain the fiction models, execute distributed or MLX jobs, benchmark hardware, validate every literature claim or run the proposed comparative studies. The suggested experiments are a curriculum, not reported results.
