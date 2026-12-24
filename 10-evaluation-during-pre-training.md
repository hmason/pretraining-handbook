## Chapter 10 — Evaluation during pre-training

Validation loss tracks pre-training progress. Task performance and regressions on important slices can change the decision. Make it trustworthy, break it down by source, report it in bits per byte when tokenizers differ, and add benchmarks only where they move at your scale.

### 10.1 A worked A/B result

![Branch B's wider mix sits below Branch A from the first checkpoint on](images/val-loss-a-vs-b.png)

*checkpoint lines in train.log for fiction-clean-337m-2pass and fiction-mixB-337m, every 5,000 updates, read 2026-12-22*

> **Reference machine.** On 23 December 2026 we froze a comparison of the measured GPT-2 runs at matched checkpoints. Lower is better.

| Step | A, clean repeated | B, broad | A − B (nats/token) |
|---:|---:|---:|---:|
| 5,000 | 3.8201 | 3.7773 | 0.0428 |
| 50,000 | 3.1849 | 3.1414 | 0.0435 |
| 100,000 | 3.0373 | 3.0007 | 0.0366 |
| 156,000 | 2.9030 | 2.8657 | 0.0373 |

Both runs used the same seed, model and validation windows. The schedules span 189,978 and 189,985 updates respectively. A shuffled both copies together. Of its first 160,000 windows, 79,711 started in the second physical copy. To measure actual re-exposure, count previously seen source offsets. B changes composition, coverage and repetition together. Its lower loss supports the broader recipe on these windows. Chapter 20 separates these factors.

The method generalizes: change one thing, hold everything else (seed, schedule, validation set, token count) fixed, and compare whole curves, not final points.

### 10.2 Making validation loss trustworthy

- **Fix the set and the windows.** Evaluate the same evenly spaced windows at every checkpoint, so successive numbers are comparable.
- **Make it big enough.** A few hundred windows track a trend; comparing runs to the third decimal needs 1–5M tokens. Evaluate milestone checkpoints and final numbers on the larger set.
- **Report bits per byte** when comparing across tokenizers. Per-token loss rewards a tokenizer that makes tokens easier, not a better model.
- **Break it down by source.** Per-source loss shows what a mixture change helped or hurt, which a single average hides.

Bits per byte converts summed nats to bits and divides by the UTF-8 bytes of the text those tokens encode:

```latex
\text{bits/byte} = \frac{\sum \text{nats}}{\ln 2 \times \text{UTF-8 bytes}}
```

```python
import math
def bits_per_byte(mean_nats_per_token, n_tokens, n_bytes):
    return mean_nats_per_token * n_tokens / (math.log(2) * n_bytes)
```

Record the validation text's byte count in the dataset manifest when packing (Chapter 4.4); the reference implementation reads it from there and reports a trend estimate using sampled token loss and whole-file token density. For cross-tokenizer decisions use [score](code/experiment.py) on identical documents. It conditions on EOD, excludes control targets and scores every text token once. See Chapter 22.

> **Reference machine.** Each evaluation reads 32 windows, about 33K of the 48.7M validation tokens: enough for a trend, not for third-decimal comparisons.

### 10.3 Benchmarks

Most standard benchmarks sit near chance below about 1B parameters. Choose ones that move at your scale:

| Scale | Benchmarks that move | Format |
| --- | --- | --- |
| 100M–400M | HellaSwag, LAMBADA, ARC-Easy, PIQA, WinoGrande (slightly) | Cloze: score each option's log-likelihood |
| 1B–3B | Add ARC-Challenge, MMLU (cloze form), GSM8K (few-shot, weakly) | Cloze; generation for GSM8K |
| 7B+ | MMLU (multiple-choice letters), GSM8K, HumanEval, MATH | Generation and letters |

If a model is unreliable at letter selection, try the **cloze** formulation, which compares the likelihood of each full answer, normalized by its length. Run them with EleutherAI's `lm-evaluation-harness` after converting a checkpoint to Hugging Face format (Chapter 18.4):

```bash
lm_eval --model hf --model_args pretrained=./hf-export,dtype=bfloat16 \
        --tasks hellaswag,lambada_openai,arc_easy,piqa --batch_size 32
```

For a domain model, a domain evaluation is worth more than any public benchmark: held-out continuation, long-range consistency, and blind pairwise judgments of samples.

### 10.4 Predicting downstream scores from small models

Benchmark accuracy jumps unpredictably with scale, but the model's log-likelihood of the correct answer changes smoothly. To predict a large run's downstream performance from small ones (a "model ladder"):

1. Fit validation loss against compute, as in Chapter 6.6.
2. For each benchmark, fit accuracy (or the correct answer's normalized log-probability) against validation loss across the small models. A sigmoid in loss usually fits.
3. Chain the two: compute → loss → accuracy.

Gadre et al. (2024) and the OLMo and Llama 3 reports use this approach. It is also the honest way to claim an architecture or data change helps downstream: show the curves, not one model's score.

### 10.5 Benchmark contamination

Training exposure compromises a benchmark as evidence of generalization. Run the decontamination of Chapter 3.5 against every benchmark you report, with a positive control. Also check the reverse: if a model does much better on a benchmark than its validation loss predicts (10.4), suspect contamination first. Synthetic data generated by other models is a common route by which benchmark text gets in (Chapter 3.8).

### 10.6 Evaluating checkpoints during the decay

A checkpoint's quality depends on where it sits in the schedule. Mid-run checkpoints of a cosine run look worse than the final model will, and WSD checkpoints from the stable phase look worse still. To compare runs or pick checkpoints:

- Compare runs at the same fraction of their schedule, or only after their decay.
- For a WSD run, branch a short decay (5–10% of the tokens so far) from the checkpoint before evaluating it, or average the last few checkpoints (Chapter 7.6) as a cheap stand-in.
- Pick the final model by validation loss on the large set, then confirm with benchmarks; the last checkpoint is not always the best after annealing on a narrow mix (Chapter 11.1).

### 10.7 Long-context evaluation

Validation loss at the training context says little about longer contexts. When context length matters, measure:

- **Loss by position**: mean loss at token positions 1–128, 129–512, and so on, up to the context length. It should keep falling with position; a plateau warrants a paired test on identical targets with distant context removed or shuffled.
- **Retrieval**: needle-in-a-haystack (a fact placed at a random depth, asked for at the end), multi-key and multi-value variants, and RULER for a broader set.
- **Real long-document tasks**: question answering over long documents, or long-range consistency in your domain.

### 10.8 Read samples

Use the same 10–20 prompts at every milestone checkpoint, at temperature 0.8 and top-p 0.95, and read the outputs. Samples catch what loss averages away: repetition loops, formatting junk leaking from a source, or a broken end-of-document token. Keep them in a file per checkpoint so you can diff them across checkpoints.

> **Reference machine.** `sample.py ~/llm-work/checkpoints/fiction-mixB-337m/ckpt.pt 'The fox stopped at the river.'`

### Exercises

1. Compute bits per byte for two models with different tokenizers on the same text, and report whether the ranking changes.
2. Evaluate HellaSwag and ARC-Easy for five checkpoints of one run, and plot accuracy against validation loss.
3. Plot loss by position for a model trained at context 1,024, evaluated at 1,024 and at 2,048.

**Advanced lab** · [20 · Design a run that can change your mind](20-experiments.md)
