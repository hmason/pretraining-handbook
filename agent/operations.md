# Operate a study

The [task directory](modules.md) answers “which procedure should I use?” The [recipes](recipes/INDEX.md) answer “which comparison can I run?” The runner is a local CPU teaching tool. It does not provision hardware, upload data or publish models.

## 1 · Orient and decide

Use the Python environment from [LABS.md](../LABS.md) and run commands from the handbook root. Read the existing evidence before starting another sweep.

```bash
python code/handbook.py module
python code/handbook.py module tokenizer
python code/handbook.py compat gqa rope
python code/handbook.py diagnose dead-experts
python code/handbook.py history
python code/handbook.py brief agent/research/masking
```

If the decision is about a different workload, explain what is changing. Use the [study template](study.md) to record the objective and strongest alternative explanation. The agent maintains that note. The run directory holds mechanical evidence. Avoid copying an earlier winning configuration without checking its assumptions.

## 2 · Preflight and run

```bash
work=$(mktemp -d)
python code/handbook.py plan masking
python code/handbook.py run masking "$work/first"
python code/handbook.py verify "$work/first"
python code/handbook.py brief "$work/first"
```

The plan trains small candidate tokenizers and counts positions without fitting a language model. It validates the named mixer, shape, vocabulary, seeds, source availability and update cap. It returns the identity and total work. The masking plan has 3 arms × 4 seeds × 30 updates × 128 positions = 46,080 target positions. This cap bounds nominal training updates. It does not bound time, memory, tokenizer fitting, or retries after failure.

The runner prints the lesson and rival account before fitting, then paired observations and the largest source regression as each seed finishes. Use `--json-events` for a stream of machine events. Translate important transitions into human terms using the [research workflow](INDEX.md). A successful command means the study ran. The baseline may still be the best decision.

## 3 · Review and record

Open REPORT.md and the individual arm files. Check denominators, seed disagreement and per-source score changes. Append an interpretation in the human's vocabulary. If the evidence contradicts a previous claim, append a correction and identify its consequences. The runner does not try to decide whether a free-form causal explanation is true.

```bash
python code/handbook.py note "$work/first" interpretation "The invalid rows absorbed probability. Masking helped, but the remaining gap warrants a separate exposure test."
python code/handbook.py history --root "$work"
```

Use the example interpretation only when supported. The note command appends a timestamped entry and prints the updated brief. A note describes evidence or a proposal. It cannot alter the declared decision rule. On a handoff read the plan, current brief, unresolved failures, then relevant per-run files.

## 4 · Bring a corpus

Use a UTF-8 JSON Lines file with one object per line. IDs must be unique strings. Supply a development split with nonempty text. Keep sealed test data outside this file. Here are two schema examples, too short for a full study.

```json
{"id":"a1","split":"train","source":"prose","text":"The pilot closed the hatch."}
{"id":"b1","split":"val","source":"prose","text":"A lantern swung above the gate."}
```

```bash
python code/handbook.py audit corpus.jsonl
python code/handbook.py clean corpus.jsonl "$work/curated"
python code/handbook.py plan tokenizer --data "$work/curated/clean.jsonl"
python code/handbook.py run tokenizer "$work/custom" --data "$work/curated/clean.jsonl"
```

Audit reports source counts, raw bytes and normalized exact exclusions. Clean writes a new file, preserving the original training text of each retained row, plus excluded IDs and reasons. The comparison key applies NFC and trims outer whitespace. Inspect indentation-sensitive records. A validation match excludes the training row. Validation duplicates are retained, so audit their statistical weight separately. Review related editions, licenses, personal data and approximate leakage using [Chapter 21](../21-corpus-engineering.md). This utility reads the corpus into memory. Use a bounded representative sample for the proxy. Treat tokenizer files, group names and per-document results as potentially sensitive.

## 5 · Change the design

Copy a JSON recipe to a new path and pass that path instead of the short name. Unknown fields fail validation. Keep study names descriptive and use different directories for changed hypotheses.

| Field | Meaning |
|---|---|
| question, prediction, rival, lesson, next_test | Human-readable study context. Write these before inspecting scores. |
| seeds, steps, max_updates | At least two distinct seeds. Fixed four windows of 32 per step. Every arm must have enough positions without implicit wrapping. |
| capacity | Common physical input and output row count. Native tokenizers need at least 256 bytes plus eight controls. |
| min_gain, max_regression | Thresholds in bits per UTF-8 byte. The first arm is the baseline. |
| arms[].name, vocab | Unique short ID and exact BPE size. A candidate must reach the requested size. |
| arms[].mask | Set true to exclude unused output rows during both training and scoring. Default false reproduces the original fixed-shape experiment. |
| arms[].sources | Optional allowlist of training sources. Tokenizer training uses the full training pool in all arms. Validation always uses all development rows. |
| arms[].kind | Preset name or an ordered array of mixers. Default dense. |
| arms[].channel, norm, loops | Channel mlp, swiglu or experts. Norm layer or rms. Loops reuse the entire stack. |
| arms[].width, lr | Default width 32, a multiple of four. Default AdamW learning rate 0.003. |

The [implementation](../code/architectures.py) accepts dense, gqa, mqa, latent, local, sparse, delta and selective mixers. Presets include window, hybrid, loop and moe. These use learned absolute positions, four query heads, one shared normalization module and an untied head. A custom list executes once unless loops is set. Every invocation of an expert layer contributes auxiliary losses. Changing layers or width changes compute. Equal updates alone do not imply equal FLOPs.

```python
# Run from code/ with the lab environment.
from architectures import Tiny
model = Tiny(384, ["delta", "gqa"], d=32, channel="swiglu",
             norm="rms", loops=2, valid_vocab=320)
```

The two layers run twice. The last 64 logits are excluded. The [compatibility records](compatibility.json) refer to specific implementations. A pair can be supported in Chapter 5's reference GPT but unsupported in Tiny. An unknown pair needs investigation.

## 6 · Interpret the rule

Average whole-development bits per byte over paired seeds. A candidate must reduce loss on every seed, reach the minimum mean improvement and stay within the maximum **mean** regression on every source. Among eligible arms choose the smallest mean score, breaking ties by declaration order. Otherwise retain the baseline. Inspect negative outcomes even if one arm wins. This rule screens candidates. A different task, a per-seed protection requirement or a noninferiority study needs a different declared rule.

The files preserve per-document bit totals and byte counts in validation order for paired resampling. A positive gain means lower loss. A positive group change means higher loss. Report the largest practical effect separately from uncertainty. Never claim independent replication from reusing the same stream, seeds and script.

## 7 · Recover and verify

```bash
python code/handbook.py run masking "$work/first" --resume
python code/handbook.py verify "$work/first"
python code/handbook_checks.py
```

Use the same recipe and data flags. Resume checks recipe, environment, source code, datasets and tokenizer identity. Each fit publishes its file before the measured event commits its digest. A crash during a fit requires repeating that fit. Earlier committed fits are reused. Never run concurrent writers in the same directory. An incomplete event line, changed committed file or missing metadata requires investigating the original and starting a fresh study if integrity is uncertain. Digests detect accidental changes under a trusted event log. They do not authenticate a malicious writer. Use the Chapter 7 trainer for model-weight checkpointing. The study runner keeps measurements and tokenizers, and discards proxy weights.
