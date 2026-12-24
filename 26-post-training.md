# 26 · From a base model to a verifiable assistant

Suppose the model writes small Python functions and explains the result. A correct explanation with broken code is a failure. So is returning code that passes the visible examples but fails hidden cases. Separate the task, training signal and evaluation before spending a rollout budget.

## 26.1 Stage the comparison

Branch from a common checkpoint. Preserve a frozen base evaluation after every stage. The following experiments answer distinct questions.

| Branch | Training signal | Paired control | Primary risk |
|---|---|---|---|
| Continued pre-training | Domain next-token loss | Equal tokens of original mix | Forgetting general skills |
| Mid-training | Curated tasks, longer documents, replay | Identical decay with original sources | Confounding schedule and data |
| SFT | Correct assistant responses | Same prompts with alternative demonstrations | Learning style without correctness |
| Distillation | Teacher samples or aligned logits | Same number of independently verified labels | Teacher errors and copied evaluation items |
| Preference learning | Pairwise choices | Frozen SFT policy | Rewarding verbosity or formatting |
| Verifiable RL | Executable or exact-answer checks | Equal-cost rejection sampling and SFT | Gaming the checker |

Budget generation, rejected candidates, tool calls, verifier execution, policy updates and evaluation. Reusing cached completions can change the behavior policy. Record its revision and sampling parameters with every rollout.

## 26.2 Construct supervised examples

Build each message as trusted role IDs and ordinary payload IDs (§22.6). For a multi-turn example supervise only the intended assistant spans. Decide whether the assistant terminator counts as a target. For code generation it often matters because the consumer expects a clean stop. Plot the decoded inputs and colored target positions for examples with tools, truncation and embedded delimiter spellings.

Shift the mask with the target, so logit i predicts ID i+1 under mask i+1. A batch with zero supervised positions produces an undefined mean. Filter or skip it consistently across ranks. Ensure that a truncated answer cannot silently become a correct terminated demonstration. Compare packing with and without document isolation. Count supervised tokens separately from processed tokens.

## 26.3 Learn preferences and audit rewards

A pairwise reward model assigns scores r to (prompt, response). Minimize −log σ(r_chosen−r_rejected). Only score differences are identified. Hold out prompt families and evaluation annotators where appropriate. Compare random orderings, equal-length pairs, paraphrases, ties and hard negatives. Check whether a length-only baseline predicts the label. Plot empirical agreement against the predicted preference probability. Read high-reward failures manually.

DPO in §11.6 instead forms each answer's log-probability difference between policy and frozen reference, then takes the chosen minus rejected difference. Sum over answer tokens only. With identical policies the margin is zero and the initial loss is ln 2. The reference must stay frozen. Test gradients as well as the value. A detached policy also produces ln 2 at initialization but cannot train.

## 26.4 Run a small verifiable policy update

[objectives.py](code/objectives.py) includes a one-token policy for addition modulo five. It samples eight answers per prompt and compares them to an exact checker. For a group with rewards [1,0,0,0], the mean is 0.25 and population standard deviation is √3/4. The winning advantage is √3, each loser receives −1/√3. Equal rewards produce zero advantage.

For each sampled token retain its original log probability. Compute ρ = exp(log π_new − log π_old) with the old side detached. Multiply by the group advantage and take the smaller of the unclipped and clipped objectives. At the first update ρ equals one, yet its gradient flows through the new policy. If both sides share gradients, the update vanishes. One update per fresh batch, as in the lab, does not exercise clipping away from one. To study clipping, reuse the frozen batch for several updates and log the fraction outside the interval.

The recorded CPU run solved 4 of 25 training prompts greedily at initialization, 7 at step 20 and 13 at step 80. These are training diagnostics. There are no unseen prompts in this tiny demonstration. Hold out operand combinations and introduce a different surface form before asking about generalization.

For longer responses, averaging over tokens upweights long answers. Averaging per-answer means gives each answer equal weight. Test both on the same sampled rollouts. Log valid group count, answer length, truncation, reward spread, policy lag, clipping fraction and divergence from a frozen reference. Extreme ratios can overflow before clipping. Reject nonfinite updates, inspect the stale batch and refresh rollouts. See [DeepSeek-R1](https://arxiv.org/abs/2501.12948) for a larger case study.

## 26.5 Build a checker worth optimizing

Separate visible training cases from private evaluation cases. Include boundary cases, malformed answers and superficially plausible shortcuts. Run generated code in an isolated disposable environment with limited resources, no credentials and no access to the host. Keep checker logic outside the submitted program. Track timeouts, invalid formats and repeated identical rewards as separate outcomes. Review a sample of accepted and rejected answers with an independent checker. A growing gap between training reward and hidden success is a stop signal.

For each task with n draws and c correct answers, estimate success with k draws by 1 − C(n−c,k)/C(n,k) for n ≥ k. Pass@k assumes success if any answer is correct. A deployed system must choose an answer. Report actual selection accuracy and cost per solved task alongside that upper bound.

**Capstone.** Starting from a small capable base model, compare supervised traces, rejection sampling and online policy updates under the same total generation allowance. Add a held-out tool environment with a recoverable error. Require correct final state, permitted actions and a bounded number of attempts. Retain unsuccessful trajectories and compare the cost of a verified success across methods.
