## Chapter 3 — Data

Data and architecture interact. Measure each against a fixed baseline. The pipeline has six stages: collect, extract, filter, deduplicate, decontaminate, then mix and pack. Every stage should write a manifest of what it kept, what it dropped and why, so a result can be traced back to its data.

### 3.1 Collect

What to collect depends on what the model is for.

| Source type | Examples | What it adds | Watch for |
| --- | --- | --- | --- |
| Filtered web crawl | FineWeb, FineWeb-Edu, DCLM, Dolma | Breadth; the bulk of every general model | Quality varies enormously; filtering is the work |
| Code | The Stack v2, GitHub dumps | Programming, and measurable gains in reasoning | Licences; auto-generated and minified files; secrets |
| Math and science | OpenWebMath, FineMath, arXiv, peS2o | Math reasoning, technical vocabulary | LaTeX extraction quality |
| Books and long documents | Public-domain books (PG-19), licensed collections | Long-range coherence, style | Licences; boilerplate headers |
| Reference | Wikipedia, StackExchange | Dense facts, Q&A format | Small; easy to over-repeat |
| Multilingual | FineWeb-2, CulturaX, mC4 | Other languages | Language-ID errors; needs a tokenizer that covers them (Chapter 15) |
| Synthetic | Rephrased web text, generated textbooks and exercises (3.8) | Format, density, coverage of rare skills | Model collapse, homogeneity, the generator's licence |

A domain model can train on its domain alone, but at small scale a share of general text (10–30%) usually helps it, because the domain alone rarely has enough tokens (Chapter 6.4).

Keep raw corpora on bulk storage; they are read once per pipeline pass. Record every source's provenance and licence in a manifest. If a model is ever released, its data's licences matter (Chapter 11.7).

> **Reference machine.** The worked examples are fiction-only. The clean pool is PG-19, StoryScope and Hidden Door; the expanded pool adds Books1, Books3, AO3 and smaller sets (`scale/build_expanded.py`). `scale/corpus_manifest.py` records provenance and licences.

### 3.2 Extract and normalize

Turn each source into plain UTF-8 documents, one record per document. Strip markup, navigation, boilerplate, tables of contents and licence headers. Keep a raw view. For prose, consider NFC and whitespace cleanup, but keep the line structure of code and poetry. Keep document boundaries: they become end-of-document tokens (Chapter 4.4). For HTML, a dedicated extractor (trafilatura, resiliparse) does much better than stripping tags. For PDFs and LaTeX, extraction quality is often the biggest quality lever there is: check a sample by eye.

### 3.3 Filter

Filters remove text you don't want the model to imitate. In order of cost:

1. **Heuristics:** length bounds, ratio of alphabetic characters, repeated lines and n-grams, mean word length, stop-word presence, language ID (fastText `lid.176` or GlotLID). The C4, Gopher and FineWeb rule sets are good starting points.
2. **Quality classifiers:** a cheap model that scores each document. Train a fastText or logistic-regression classifier on positive examples you want more of (curated references, or documents an LLM rated as educational, as FineWeb-Edu did) against random crawl. Calibrate thresholds per source on labeled samples. Compare retention against random and score-weighted sampling.
3. **Perplexity filters:** score documents with a small reference LM and drop the tails, both the incoherent high end and the repetitive, templated low end.
4. **Safety and privacy:** remove or mask personal data (emails, phone numbers, IP addresses, with regexes or a NER model), and filter toxic or sexual content by URL blocklists and classifiers, to the degree your use needs.

Always check a filter by reading what it drops: sample 50 rejected and 50 kept documents near the threshold. A filter that silently drops a dialect, a format (tables, dialogue) or a topic is a common source of model gaps.

> **Reference machine.** `scale/fiction_dedup.py` trains a logistic regression on bag-of-token features, labelled from Books1's Smashwords categories (fiction vs. nonfiction, poetry, plays), and gives every document a `p_fiction`.

### 3.4 Deduplicate

Excessive duplication can increase memorization and crowd out coverage. Do it at three levels:

- **Exact:** hash normalized whole documents and keep one copy. Prefer the validation copy when a document appears in both splits.
- **Near-duplicate:** MinHash over n-grams with locality-sensitive hashing. Typical settings: 5-gram word shingles (or 13-token windows), 128–256 hashes, a Jaccard threshold of 0.7–0.8. Keep one document per connected group. This catches mirrors, different editions and lightly edited copies.
- **Substring (optional):** suffix-array dedup of long repeated spans, such as boilerplate, cookie banners and licence text. Worth it for web data; rarely needed for books.

Measure overlap across sources. Compare global removal with per-snapshot removal before choosing a policy. `datatrove` implements all three at scale.

> **Reference machine.** `fiction_dedup.py` keeps the 128 smallest distinct hashes of all 13-token windows per document. It links documents sharing at least 50% of sketch values and keeps one per group, preferring the clean-pool copy.

### 3.5 Decontaminate

Exclude held-out targets and related examples. Quantify residual overlap and test the sensitivity of each score. Index long n-grams (13–50 tokens) of evaluation text and probe training documents. Review shared boilerplate before removing or masking confirmed overlaps. Add short-answer and fuzzy controls (§21.4). Then run a **positive control**: insert known evaluation passages into a copy of the data and confirm the detector finds them. Without it, "no contamination found" may only mean the detector is broken. Repeat decontamination for every new benchmark you adopt (Chapter 10.5).

> **Reference machine.** `build_expanded.py` indexes every 32-gram of every held-out text and probes each candidate at stride 16. Zero documents reached the eight-hit exclusion threshold. The maximum was five. A separate exact search found 0 of 1,208 held-out 24-token spans and 100 of 100 training controls. Those controls test only that second search. See Chapter 21 for offset and length tests.

### 3.6 Mix

A mixture sets how many tokens each source contributes and how many times each is repeated.

- **Repetition.** Use one, two and four exposures as experimental conditions. Estimate diminishing returns separately for each distribution and model budget. See [Muennighoff et al.](https://arxiv.org/abs/2305.16264).
- **Upweight small, high-quality sources**, but by no more than a few epochs each.
- **Choose weights by experiment, not by taste.** Train several small proxy models (20–100M) on different mixtures at equal compute and compare per-source and downstream loss. DoReMi (Xie et al., 2023) learns weights with a small proxy model; RegMix (Liu et al., 2024) fits a regression from many tiny runs' mixtures to their losses and picks the best predicted mix. Both transfer imperfectly across scale, so confirm the winner at a second size.
- **Code and math help reasoning** even in models not meant for them. Most general recipes include 10–25% code.

> **Reference machine.** Branch B (`data/fiction-mixB-32k`) is 6.23B training tokens: 3.11B from the clean pool (one pass, 50%) and 3.11B of expanded fiction (50%), plus 2.3M of Hidden Door repeated once. Branch A trained on the clean pool twice instead. The pair compares two recipes at almost equal token budgets (Chapter 10.1 has the result).

### 3.7 Curriculum and annealing

Order matters less than mixture, with one exception: what the model sees last shapes it most. Most recipes hold the mixture fixed and then, during the final learning-rate decay, shift toward the highest-quality data (Chapter 11.1). Simple "easy to hard" orderings within pre-training have shown small and inconsistent gains. Test any curriculum at proxy scale against a shuffled baseline before trusting it.

### 3.8 Synthetic data

Generated text is now a large part of many training mixes, especially for small models. Common forms:

- **Rephrasing:** an LLM rewrites web documents in a cleaner style (Wikipedia-like, Q&A), which raises information density per token (WRAP; Maini et al., 2024).
- **Textbooks and exercises:** generated explanations and problems for topics the natural data covers thinly (the Phi models; Cosmopedia, used in SmolLM).
- **Verified data:** math and code where answers can be checked automatically, so wrong samples can be filtered out.

Rules for using it: keep the generator's licence terms; deduplicate synthetic data against itself, since generators repeat; measure diversity (n-gram and embedding spread), not just quality; decontaminate it against benchmarks, since generators can reproduce them; and keep a large share of natural data. Training mostly on a model's own outputs, generation after generation, narrows the distribution ("model collapse").

### 3.9 Validation split

Group related editions, repositories and mirrors before splitting. Freeze development and sealed test groups before fitting any filters or tokenizer, so no document straddles splits. Freeze it and reuse it across runs: that is what makes losses comparable between runs. Make it large enough (at least several million tokens) and keep per-source tags, so you can report loss by source (Chapter 10.2).

> **Reference machine.** `fiction-clean-32k`, `fiction-clean-32k-2pass` and `fiction-mixB-32k` all hard-link the same `val.bin` (48.7M tokens).

### Exercises

1. Run a heuristic filter over 10,000 web documents. Read 50 rejected and 50 kept near the threshold, and change one rule based on what you see.
2. Implement MinHash near-dedup for a corpus of 100K documents, and measure how the number of removed documents changes between Jaccard thresholds 0.6, 0.7 and 0.8.
3. Build a decontamination check with a positive control. Insert 100 evaluation passages into the data and confirm all 100 are found.
4. Train three 20M-parameter models on three different mixtures at equal tokens and compare per-source validation loss.

**Advanced lab** · [21 · From messy sources to auditable training streams](21-corpus-engineering.md)
