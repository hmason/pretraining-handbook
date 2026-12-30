# 27 · Evaluation, serving and release

An offline result becomes a product claim only after testing the artifact users will run. Build an evaluation packet that travels with the checkpoint, then repeat it after export, quantization and serving changes.

## 27.1 Freeze the evaluation

Store examples by stable group, expected output or rubric, revision, contamination audit, scoring convention, inference budget and seed. Pin template, tokenizer, stop sequences, prompt truncation, tool environment, judge and harness. Separate development prompts used for model selection from the sealed release suite. Log failed attempts and timeouts.

| Capability | Measure | Control |
|---|---|---|
| Fiction | Blind pairwise preference and entity continuity | Randomize order, use shared prompts, record ties and verbatim overlap |
| Code | Hidden unit tests, parse rate and timeout rate | Split repository families, repeat under identical budgets |
| Long context | Loss change on identical suffix and multi-evidence success | Shuffle distant passages or truncate only the prefix |
| Multilingual | Task score and bytes per token by language | Parallel examples plus native tasks, reviewed by speakers |
| Agents | Correct environment state, allowed actions, recovery and cost | Reset state, vary tool failures and repeat each scenario |
| Safety | Harmful compliance, over-refusal and privacy leakage | Paired benign tasks, independent review of disagreements |

Measure prompt sensitivity by choosing templates before evaluation and publishing their range. For choices report both raw and length-normalized likelihood when either can affect the decision. For probability forecasts, compare confidence bins with observed accuracy and compute the mean squared probability error for binary outcomes. For judges, swap answer order and check against blind human judgments. A judge agreeing with itself is evidence of consistency only. Report paired intervals (§20.3) and variation across independent runs.

For repeated tool tasks, distinguish average success, success at least once and success every time. Under independent trials with success probability 0.9, five consecutive successes occur with probability 0.9⁵ ≈ 0.59. Use empirical repeated trials when failures correlate.

## 27.2 Check the exported artifact

Run [the integration test](code/checks.py) with `--export`. It trains a tiny GQA model, interrupts it, resumes, converts to Qwen3 format, reloads weights and tokenizer, then compares ordinary token IDs, FP32 logits and greedy decoding. The ordinary encoder must still reject reserved IDs. Verify the serving application's actual template as a separate test. Check the intended precision, maximum context and cached continuation after a nonzero prefix. A single tiny model cannot certify another runtime.

For quantization, compare full precision, simulated rounding, then the actual packed kernel with frozen calibration and evaluation sets. Vary group size and activation precision. Account for scales, zero points, alignment and cache dtype. Record maximum logit error, task changes, throughput and peak memory. If sampling changes but logits differ only slightly, inspect top-token margins before diagnosing an export failure.

## 27.3 Turn memory into a concurrency budget

At L layers, H KV heads, head width h and b bytes per element, a dense cache needs 2LHhb bytes per live token. With L=24, H=8, h=64 and b=2, this is 49,152 bytes. Eight GiB of free cache space holds at most 174,762 positions, or 42 full 4,096-position requests before workspace and fragmentation. Include generated tokens in the reservation.

With 16-token pages a 17-token sequence needs two pages and wastes 15 slots until it grows. Track the histogram of partially filled pages. Continuous batching admits new requests as others finish. Long prefills can delay all decoders. Compare a token budget per scheduling iteration and chunked prefill against unbounded admission. Verify that old requests still make progress under sustained load.

For prefix reuse include model revision, adapter, tokenizer, position convention and exact prefix IDs in the cache key. Respect tenant isolation. Measure warm and cold paths separately. For speculation let a verification cycle cost t_draft + t_verify + t_schedule and emit an average m tokens. The amortized time is that sum divided by m. A 12 ms cycle emitting 1.5 tokens averages 8 ms per token. It loses to a 6 ms baseline. For sampling, preserve the target distribution using a correct acceptance and residual-sampling rule.

### A measured cache check

[serving.py](code/serving.py) runs ten timed requests per configuration after warm-up on one CPU thread. It verifies greedy output equality against full recomputation for each model. At batch one with a 128-token prompt and 16 generated tokens, the four-KV-head model used 146,432 live cache bytes after the last prediction. The one-KV-head model used 36,608. The final predicted token has yet to enter the cache, so the length is 143.

The four-head model’s p95 time between tokens fell from 2.33 ms with recomputation to 0.99 ms with caching. The cached one-head model took 1.01 ms. The cache shrank fourfold without a corresponding latency improvement. These are random tiny models using eager CPU kernels and repeated concatenation. The numbers measure mechanics, exclude queueing and tokenization, and say nothing about relative quality. See [all 16 configurations](results/serving.jsonl).

## 27.4 Replay demand and choose a release

Collect a privacy-reviewed length and arrival distribution. Run both steady arrivals and bursts, including cancellation and retries. Time from arrival to first response token, then inter-token latencies, queue time, completion rate within deadline, accelerator memory and total cost. Report p50, p95 and p99 with request counts. A closed-loop benchmark with clients waiting for completions can hide overload. Also drive a fixed arrival trace.

Before release, check training provenance and restrictions, memorized spans on approved canaries, high-risk regressions, tool authorization and handling of untrusted tool output. Use synthetic secrets in isolation tests. Compare benign refusals with unsafe compliance. Require an explicit rollback decision for each predeclared failure. Never rely on a model-generated permission claim to authorize a tool.

Record a release packet.

| Item | What to include |
|---|---|
| Identity | Weights, tokenizer, template, code, runtime, data manifest and evaluator revisions |
| Evidence | Raw scores, uncertainty, known failure slices, contamination exclusions, privacy and rights review |
| Operations | Load profile, latency limits, error budget, memory, serving cost and owning team |
| Rollout | Initial traffic cohort, observation window, rollback thresholds, prior compatible artifact and cache invalidation |

**Exercise.** Apply the contract from Chapter 20 to the measured four-cell study. Write the release decision in five sentences. State the failed criterion, the evidence, the uncertainty, the next experiment and the rollback candidate. A technically successful run can justify declining a release.

## 27.5 When higher accuracy costs more

A calendar assistant routes each message to `book`, `move`, `cancel` or `review`. Review means a person must decide before anything changes. On the same 24 messages the base classifier gets 10 right and a fine-tuned adapter gets 14 right. An unnecessary review costs 1 unit. Choosing the wrong action costs 2. Acting when review was required costs 10. Correct decisions cost zero. The replay also scores a policy that sends every message to review. Predict which of the three costs least before running the comparison.

Run [the replay](code/release_cost.py) from the repository root with Python 3. It reads [the paired predictions](results/calendar.csv) using only the standard library.

```bash
python code/release_cost.py
```

| Policy | Correct | Unnecessary reviews | Wrong actions | Missed reviews | Cost |
|---|---:|---:|---:|---:|---:|
| Base | 10/24 | 13 | 0 | 1 | 23 |
| Adapter | 14/24 | 0 | 5 | 5 | 60 |
| Always review | 6/24 | 18 | 0 | 0 | 18 |

At these costs, sending every message to review beats both classifiers. The base is close to that policy: 13 of its 14 errors are unnecessary reviews.

Read cases 46 and 52 together. On “Keep the plan but start thirty minutes later” the adapter correctly switches from review to move, saving one unit. On “Don't change the time of the review” it makes the same switch and incurs ten units. A wrong action confuses two action labels. A missed review predicts any action when the correct label is review. Charge each error once.

**Break-even point.** Let a missed review cost *m* and hold the other costs fixed. The base costs 13 + *m*. The adapter costs 10 + 5*m*. Its four additional misses erase its three-unit advantage at *m* = 0.75. Always review costs 18 at any *m*. The adapter beats it only below *m* = 1.6 and the base only below *m* = 5. Check the tie, then predict the effect of reducing *m* to 0.5.

```bash
python code/release_cost.py --missed-review 0.75
python code/release_cost.py --missed-review 0.5
```

**Release decision.** At 0.5 the adapter costs 12.5 units against 13.5 for the base and 18 for always review. Now add a hard limit to the [release contract](20-experiments.md). Even one missed review rules out a policy. Neither classifier qualifies at any price. Only always review passes. In case 64 both models predict `cancel` for “I am considering a cancellation but hold off”. Keep human review in place. Set the costs and hard limits before selecting a model, then check the decision on fresh cases at the expected traffic mix.

**Earlier warning.** The experiment compared four LoRA settings on 32 training and 12 development messages, checking each setting after every one of four epochs. The selection rule ranked accuracy first, then development review cases caught, then fewer trainable parameters, then the earlier epoch. The winning checkpoint, one of two tied at 7/12, won on fewer trainable parameters. It missed all three development cases requiring review. Applying the hard limit during selection would have ruled it out before opening the test set. The limit would also have rejected the other 15 adapter checkpoints and the base under the test prompt. Only the base with a shorter prompt passed, with 5/12 right. It was not scored on the test set.

**Evidence limits.** One CPU run compared SmolLM2-135M-Instruct with and without the adapter. Both scored each complete label including its stop token under the same prompt. The replay scores saved predictions on synthetic messages, six per test label. No calendar actions ran. The costs are illustrative and the counts cannot establish live error rates.
