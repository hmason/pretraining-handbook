# 21 · From messy sources to auditable training streams

An extractor removes a navigation bar, a minus sign in an equation and the spaces before a Python return statement. The output is shorter and scores better under a prose classifier. Two of those edits have destroyed the training target. This chapter builds the measurements that catch them.

## 21.1 Keep three views

Retain a restricted source record where permitted, a matching view for finding related documents and a training view for the model. Give each record a stable ID, snapshot, parent, source family, language scores, permitted uses, transform versions, output digest and reason codes. Use explicit provenance for synthetic children so a parent exclusion can propagate. Restrict raw access, log removals and rebuild affected shards when permissions change.

| Raw fixture | Expected training decision | Regression test |
|---|---|---|
| `<nav>Home</nav><main>3 &lt; 7</main>` | Retain the inequality | Extracted body contains the less-than symbol |
| `def f():\n    return -1` | Keep indentation and sign | Parse the normalized source and compare syntax trees |
| A two-column article with a repeated page heading | Remove repeated marginal text and restore reading order | Label the first and last line of each column by hand |
| A table with a missing cell | Serialize headers, rows and empty cells | Read back the same number of fields per row |
| A short Japanese answer inside an English discussion | Retain with a mixed-language flag | Check the language distribution before and after length filters |

Sample by source and failure mode. Compare two HTML extractors on the same records. Label content retention and boilerplate independently. On scanned pages track replacement characters, reading order and symbol errors separately. Repetition near page borders is evidence for a header. Repeated dialogue in the middle of a story may be intentional.

## 21.2 Calibrate a filter

Keep an unbiased random audit set. Also label uncertain cases and disagreements to improve the model. Oversampling disagreements changes the apparent error rate. Record each sampling probability π and weight the sampled example by 1/π when estimating population totals.

For example, among 1,000 accepted items a random audit finds 90 useful items in 100. Among 9,000 rejected items it finds 10 useful in 100. Estimated precision is 90%. Estimated recall is only 900/(900+900) = 50%. A filter can look excellent when reading accepted text and still discard half the useful material.

Fit a classifier on source-disjoint examples. Check reliability by plotting the observed positive fraction in each score bin. Compare three policies at the same retained token budget.

1. A common threshold.
2. A threshold per language and format, chosen on development data.
3. A probability of retention by quality bin, with a floor for underrepresented sources.

Report document and token retention separately. Read rejected material from the largest losses. Run equal-budget proxy training against random sampling. If the classifier merely identifies a publisher's formatting, performance on held-out publishers will expose it.

## 21.3 Deduplicate without losing rare material

Use [inspect](code/corpus.py) to see how matching normalization can differ from training text. Begin with exact normalized duplicates. For near matches, form word or token shingles. If A has 100 distinct shingles, B has 80 and 70 overlap, Jaccard is 70/110 ≈ 0.636. Containment in the shorter document is 70/80 = 0.875. A chapter embedded in an anthology may have nearly complete containment with low Jaccard.

For independent MinHash rows, the probability of equality for one row is Jaccard s. A band of r rows matches with probability sʳ. With b independent bands the probability of at least one candidate hit is

```text
P(candidate) = 1 − (1 − s^r)^b
```

At b = 16, r = 8, the probability is about 0.947 at s = 0.8 and 0.061 at s = 0.5. Recompute similarity for candidates. A bottom-k sketch sharing one hash ordering has different dependence. Calibrate its actual overlap statistic on labeled pairs.

Partition by band and key, sort within each partition and deduplicate candidate pairs across bands. A bucket of 10,000 records generates nearly 50 million pairs. Inspect high-frequency templates before allowing those buckets to dominate the shuffle. Record CPU time, peak RAM, network bytes and recall lost from skipped buckets. For long shared spans, compare chunk hashes or a suffix array on a bounded shard and verify matches against original offsets.

A matches B and B matches C. If A and C cover different chapters, keeping only B can remove unique material. Group the family for splitting, then choose representatives using direct similarity, coverage, extraction quality and permitted use. Preserve an audit edge from each dropped record to its retained counterpart.

## 21.4 Measure what a leak detector can see

Run the following from the code directory.

```python
from corpus import inspect
held = ["one two three four"]
for offset in range(4):
    sample = "prefix " * offset + held[0]
    print(next(inspect([(offset, sample)], held, k=4, stride=2)))
```

The exact four-word passage is missed at odd offsets. In the historical 32-token scan with stride 16, a single continuous match needs at least 32 + 7 × 16 = 144 tokens to produce eight aligned probes, and 159 to guarantee eight at any offset, assuming no other matches. Scattered hits can also reach the threshold. A short answer can leak without any flag.

Maintain a test matrix of passage lengths, offsets, edits, translated questions, solutions and unrelated boilerplate. Inject positives into a disposable training copy, run each detector separately and review false positives. For fuzzy retrieval, label nearest neighbors and measure recall before widening exclusions. Report scores on the original and cleaned benchmark with the number removed. Freeze held-out groups before training the tokenizer, filters or synthetic generator. A new benchmark adopted later needs a retrospective audit.

## 21.5 Specialized recipes

**Code.** Split by repository family including forks and mirrors. Keep paths and dependency order when useful. Separate generated files, vendored copies, minified bundles and tests. Quarantine secrets and sensitive records before distribution. For fill-in-the-middle choose a contiguous span inside one file. Emit trusted prefix, suffix and middle IDs around separately encoded fragments. Reassemble the original and run parser checks. Evaluate on disjoint repositories with isolated tests.

**Math.** Parse delimiters before stripping markup. Keep equation labels and links to definitions, normalize repeated macros in a reversible view, and sample rendered expressions. Test answer equivalence under unit changes and alternative simplifications. Split related problem variants together. A verifier that checks only the last number can reward a wrong derivation.

**Languages.** Measure script and language separately. Audit mixed-script and short records, dialects, transliteration and named entities. Inspect whether a tokenizer change shifts the realized language budget even when source byte weights are stable.

**Synthetic material.** Record teacher revision, decoding settings, parent, prompt family, generated answer, verifier revision and rejection reason. Estimate false accepts using independent review. Compare replacement of natural examples at fixed tokens with augmentation at higher compute. Deduplicate against natural parents, synthetic siblings and sealed tests. Measure diversity by task family as well as wording.

## 21.6 Mix, pack and recover

If a source has U usable tokens and desired share w in a D-token run, its expected exposures are wD/U. With 100M tokens, a 20% share of 2B requires four exposures. A two-exposure cap frees 200M tokens. Redistribute across uncapped sources in proportion to their remaining weights and repeat until all constraints hold. If aggregate capacity is insufficient, change the budget or collect data. Log actual draws and distinct source offsets.

For production, partition by stable ID and transform revision. Write immutable shards with local offsets and counts, verify the checksum, then publish a manifest only after all shards succeed. Retry by shard ID. Keep packing buffers bounded by a token budget. Save the global cursor, partially consumed document, shuffle buffer and sampling RNG or reconstruct them deterministically. The [fixture writer](code/corpus.py) streams output one record at a time and intentionally uses a small re-iterable input collection.

Run [pipeline.py](code/pipeline.py) for a content-addressed shard writer and cursor. It simulates interrupted publication and a damaged shard. Its JSON lines make offsets readable. Convert to a compact format for production. Rebuilding replays the source and reuses verified output.

For best-fit packing, maintain bins indexed by remaining capacity. Place each document into the smallest sufficient gap and flush old bins to bound memory. Compare against flat packing on utilization and truncated spans. For isolation use a causal mask intersected with equality of document IDs. Reset positions as appropriate. Mask the shifted target at a boundary or place an explicit beginning token inside each new segment. The [isolation test](code/checks.py) changes an earlier document and checks the next one's outputs.

**Exercise.** Add a corrupted HTML record, a mirrored repository, a poem with a repeated refrain and a held-out fragment at every stride offset. Submit the lineage of every rejection, the confusion matrix by source, a recovery log after a failed shard write and a proxy-run comparison.
