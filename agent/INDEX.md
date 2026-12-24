# Autonomous research with a human collaborator

**A useful outcome is that the reader can predict what might happen in a new experiment and explain why.** A model improvement is one outcome of a study. Learning which assumption failed can be just as useful when the candidate loses.

[Walk through a tokenizer decision](tokenizer-case.md) · [Start a study note](study.md) · [Run the labs](../LABS.md)

## Start with a decision

| I want to… | Open |
|---|---|
| Find the relevant procedure without loading the whole book | [15 engineering modules and skills](modules.md) · [Machine-readable registry](capabilities.json) |
| Plan, run and recover a local comparison | [Commands and formats](operations.md) · [Five executable recipes](recipes/INDEX.md) |
| Choose the next experiment or preserve a negative result | [Research methods and evidence](research/INDEX.md) |
| Check a proposed combination or investigate a failure | [Compatibility](compatibility.json) · [Diagnostics](diagnostics.json) |
| See a new hypothesis tested end to end | [What masking unused output classes changed](research/masking.md) |

For a two-minute introduction, run `python code/handbook.py brief agent/research/masking` from the handbook root. To predict the outcome first, read the [original case](tokenizer-case.md) before opening the brief.

## How to work together

Start with the human's decision. Use what they have already said about the workload and constraints. When their prior view is unknown, state your own working hypothesis and leave room for correction. Never attribute an assumption to the reader merely because it seems plausible.

Use two levels of explanation. In conversation, give the consequence first, then the smallest example that explains it. Put derivations, plots, configurations and raw evidence in the linked study note. If the reader asks for more depth, work through the relevant calculation using their numbers. If they correct a premise, record which predictions and earlier decisions it affects.

A useful progress update might read as follows.

> The larger vocabulary compresses the training text into fewer tokens. That also means fewer weight updates if we stop after one pass. I’ll compare the same documents and then the same number of updates. The two tests answer different questions.

That explanation gives the reader something to predict before the measurement arrives. It also makes the agent's next action open to challenge.

## The stages of a study

Each row gives the reader one more piece of the explanation. Record the stage in the note when it occurs. A short study can cover several rows in one message. A surprising result can send the study back to an earlier stage.

| Stage | Explain to the human | Evidence to keep |
|---|---|---|
| 1. Frame the decision | What choice will change? Which failure would outweigh a better average? | Objective, protected cases, budget, stopping rule |
| 2. Establish a baseline | What does one unit of the metric mean? Show a familiar example and the current result. | Run identity, units, source slices, uncertainty |
| 3. Locate the bottleneck | Which constraint appears to bind? Give one other explanation that fits the evidence. | Profile, sample or failure trace |
| 4. Make a prediction | If the proposed mechanism operates, what should change? What result would weaken it? | Dated prediction before inspecting results |
| 5. Design the comparison | What changes, what stays fixed, and what still varies together? | Matched controls, confounders, primary measure |
| 6. Choose the budget | What information does the cheapest useful test buy? When will more compute cease to help the decision? | Expected cost, limit, escalation rule |
| 7. Verify implementation | Which silent bug could imitate success? Explain why a specific test would expose it. | Positive and negative controls, failures and repairs |
| 8. Run the proxy | What has actually been observed so far? Which conclusion must wait for completion? | Comparable checkpoints, consumed budget and anomalies |
| 9. Interpret results | Compare prediction with outcome in the original units. Identify who gains, who loses and which explanation survives. | Effect size, slices, uncertainty and rival accounts |
| 10. Replicate or challenge | Would a new seed, dataset, scale or operating condition overturn the result? | Per-run outcomes and remaining limits |
| 11. Advance, reject or defer | What decision follows under the original constraints? How would another constraint change it? | Decision, rejected options, cost, reversal criterion |
| 12. Consolidate learning | Which earlier assumption changed? Give a fresh case the reader can now reason about. | Current understanding, unresolved question and next discriminating test |

### When the evidence is awkward

- **An implementation check fails.** Explain the direction of likely bias. Mark affected comparisons as invalid, fix the test and rerun before drawing a model conclusion.
- **The result barely moves.** Report the smallest effect that matters and what uncertainty still permits. A noisy tie cannot establish equivalence.
- **The ranking reverses.** Identify the condition that changed. Keep both observations and narrow the rule. Avoid inventing a causal explanation for a correlation.
- **The human changes the objective.** Preserve the original result. Show what the new criterion would select and whether fresh evidence is needed.
- **The experiment runs for hours.** Use milestones that answer a question, such as the first comparable checkpoint or a stability check after warm-up. Keep routine utilization and loss logs available separately.

## Choose the right lesson for the task

| If the agent is working on… | The human should be able to explain… | Start here |
|---|---|---|
| Data | Why a better average can hide a worse target domain | [Mixtures](../20-experiments.md) and [filter audits](../21-corpus-engineering.md) |
| Tokenizers | Why the meaning of an equal budget changes the ranking | [Tokenizer lab](../22-tokenizer-engineering.md) |
| Architectures | Why fewer stored parameters can still require more work | [Architecture lab](../23-architecture-lab.md) |
| Training and optimization | Why a winner at the edge of a sweep calls for another rate | [Optimizer trials](../24-optimization.md) |
| Distributed training | Why averaging rank means can overweight a few labels | [Unequal masks](../25-distributed-training.md) |
| Debugging | Which observation separates a data problem from a numerical one | [Diagnostics](../17-debugging.md) |
| Post-training | How a policy can improve its reward without improving hidden-task success | [Verifiers](../26-post-training.md) |
| Inference and release | Why a fourfold cache reduction may leave latency unchanged | [Serving measurements](../27-release.md) |

## Keep the explanation cumulative

Maintain the [study note](study.md) next to the experiment artifacts. The top should answer what we believe today, why, and what might change it. Beneath it, append the original predictions, observations and corrections in order. Another agent resuming the study should be able to reconstruct the decision from that evidence.

Offer occasional optional prediction exercises. Supply an answer the reader can reveal or read later. Keep working while they consider it. If they choose to share their reasoning, use it to adjust the next explanation. Silence provides no evidence of comprehension or agreement.
