# Which tokenizer should we train with?

**A worked replay of [Chapter 22](../22-tokenizer-engineering.md).** The measurements come from the [recorded CPU trials](../results/cpu.jsonl). The predictions below are reconstructed for teaching. They were not registered before those runs. Open each section in order to reason alongside the agent.

## 1–2 · Set the decision and establish the baseline

We have 11,694 bytes of short prose and Python examples. Our baseline vocabulary has 320 entries. Would moving to 384 entries make the model a better predictor?

We score both models on the same 40 held-out documents. The unit is **bits per byte**. A model that assigns more probability to the actual text needs fewer bits to describe it. Lower is better. Measuring per byte lets us compare models that cut the same sentence into different numbers of tokens.

The 320-entry tokenizer uses 4,671 training positions including boundaries. The 384-entry tokenizer uses 4,174. That saves about 11% of the positions. **Would you choose 384 now?**

<details>
<summary>3–4 · Locate the constraint and make a prediction</summary>

A larger vocabulary can place more text in a fixed number of positions. If positions are scarce, I expect 384 to help. But a one-pass job stops as soon as the text runs out. With 128 positions per update, the 320-entry run takes 37 updates and the 384-entry run takes 33, rounding each final partial batch up.

**What changed in our understanding?** Better compression changes both how much material fits and how many times we adjust the weights. If the larger vocabulary loses on one pass, the claim that better compression always improves prediction fails.

</details>

<details>
<summary>5–7 · Design, budget and verify the comparison</summary>

We can settle two different decisions cheaply with the [same CPU harness](../code/experiment.py).

| Decision | What stays fixed | What still changes |
|---|---|---|
| We have enough time to read the corpus once. | Documents, order, width, test text | Steps, token count and native vocabulary head size |
| We have enough compute for 30 updates. | 3,840 positions, dense matrix shapes, 384 output rows, test text | Text covered and number of unused classes |

Two candidates × two conditions × two seeds gives eight relevant trials from the larger sweep. This can expose a reversal. It cannot justify a large training purchase.

A scoring bug could reward a tokenizer for skipping bytes. The [uniform-model check](../code/checks.py) tests the total against a known answer. If all V tokens are equally likely, each costs log₂(V) bits. Multiply by the number of text tokens and divide by the original byte count. The equality would fail if the scorer silently omitted a target while keeping the denominator fixed.

</details>

<details>
<summary>8 · Reveal the first result. Does compression predict quality?</summary>

On one pass, the mean score is **1.387 for 320 entries and 1.510 for 384**. The smaller vocabulary wins by about 0.123 bits/byte despite using more positions.

The simple compression rule failed. The extra updates might help, and predicting among fewer classes might also help. This comparison changes both. We cannot assign the improvement to either mechanism alone.

**Predict the next result.** If each model gets exactly 30 updates with the same output size, which advantage remains for 384?

</details>

<details>
<summary>9–10 · Change the constraint and check both seeds</summary>

The larger vocabulary covers 10,767 bytes in the allotted positions. The smaller one covers 9,668. This time **384 wins**, averaging 1.599 against 1.689 bits/byte.

| Budget | Seed | 320 entries | 384 entries | Lower loss |
|---|---:|---:|---:|---|
| One pass | 11 | 1.370 | 1.470 | 320 |
| One pass | 22 | 1.405 | 1.550 | 320 |
| Fixed shape and updates | 11 | 1.596 | 1.548 | 384 |
| Fixed shape and updates | 22 | 1.781 | 1.651 | 384 |

Both seeds reproduce the direction within each condition. They share the same narrow templates. We have evidence for a budget-dependent ranking here and little evidence about a new language or a billion-parameter model.

A plausible explanation is that the extra readable text helped. Another is that the unused output rows hurt the smaller tokenizer. To test the latter, repeat the fixed-shape comparison with invalid logits masked during training and scoring. This was the open question at the end of the original study. The follow-up appears below.

</details>

<details>
<summary>11–12 · Decide and apply the lesson to a new case</summary>

For another run of this fixture, choose 320 under the original one-pass recipe or 384 under the 30-update recipe. For a new corpus, test both on its actual budget. The reusable conclusion is that **a tokenizer changes how a training budget translates into text exposure and optimizer updates**.

Suppose the next job must finish in one hour. Is that the same as 30 fixed-shape updates?

**Worked answer.** Only if update time is equal and overhead is negligible. Measure sustained bytes per second, including loading and evaluation, then compare quality at the same elapsed time. A larger head could erase the time saved by shorter sequences. This makes a different prediction from choosing whichever tokenizer produces the fewest tokens.

</details>

## Follow-up

The proposed masking experiment has since been run. Before revealing it, predict whether the unused output rows account for the entire difference. [Read the prospective prediction and the results on four paired seeds](research/masking.md).

[Back to the workflow](INDEX.md) · [Inspect the complete comparison](../results/cpu.md)
