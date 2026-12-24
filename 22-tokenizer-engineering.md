# 22 · Build, compare and ship a tokenizer

A tokenizer controls the units of computation and the targets the output layer must learn. A longer token can save context while creating a rare class whose embedding receives few useful updates. Measure both effects.

## 22.1 Set the sampling budget

Decide whether the training distribution is specified in documents, bytes or tokens. Ten MB at two bytes/token consumes twice as many positions as ten MB at four. For target token fractions wᵢ and pilot estimates bᵢ bytes/token, draw bytes in proportion to wᵢbᵢ. Refit and measure the realized fractions. Avoid circular claims by evaluating on a frozen multilingual panel independent of the training sample.

Deduplicate first. Limit the contribution of a single repository or volume. Include code, structured records, natural dialogue, mixed scripts and the actual application syntax. Keep counts per ID by source. Distinguish never-used reserved IDs, rare input rows and padded output rows. A tied softmax still updates a row as a negative class even when it never appears as an input.

## 22.2 Scale the byte-pair trainer

In §15.5 the cost of each merge includes every distinct chunk. In [segmentation.py](code/segmentation.py), `indexed_bpe` stores the chunks that currently contain each pair. The heap contains negative counts and the negative pair IDs to reproduce the reference tie break. Old entries stay in the heap until popped. Reject them if their recorded count no longer matches.

Trace `aaaaa` with multiplicity two. Four overlapping adjacent pairs per occurrence contribute eight votes for aa. A left-to-right merge consumes only two nonoverlapping pairs per occurrence. The result is [256,256,97]. Both new pairs have two votes. The tie break selects (256,256). Counting replacements instead of adjacent pairs would have changed the first score.

For each affected chunk, subtract every old weighted contribution, merge, and insert the new contributions. This design rescans affected chunks. A faster implementation stores occurrence links and updates only neighboring edges. With highly repetitive strings a global heap can accumulate stale entries faster than live ones. Rebuild from live counts when the heap outgrows a measured memory budget.

**Lab.** Feed both implementations identical pre-split chunks. Compare the full merge trace for shuffled inputs, repeated pairs, ties and early exhaustion. Measure peak resident memory, bytes per second and the share of chunks revisited per merge. Independent libraries can label byte values and merge ranks differently. Compare on one shared rank table before diagnosing a mismatch.

## 22.3 Unigram as a graph problem

For background on sampling segmentations, see [Kudo’s subword regularization paper](https://arxiv.org/abs/1804.10959). Make a node at each character boundary. An edge from i to j denotes a vocabulary piece spanning those characters, with weight p(piece). The sum of all path weights is the probability mass assigned to this string under the segmentation model.

For `ab`, assign probabilities 0.4, 0.3 and 0.3 to a, b and ab. The split path weighs 0.12, the single piece weighs 0.30, and the sum is 0.42. The Viterbi path is [ab]. Its posterior probability is 5/7.

Let F[0]=1 and B[n]=1. In increasing order add F[i]p to F[j] along every edge. In decreasing order add pB[j] to B[i]. The expected count contributed by that edge is F[i]pB[j]/F[n]. Sum by piece across the corpus and renormalize. To sample a path at i, choose the next edge with probability proportional to pB[j].

```python
from segmentation import unigram, em
from random import Random
p = {"a": .4, "b": .3, "ab": .3}
print(unigram("ab", p))
print(unigram("abab", p, Random(4)))
print(em(["ab", "aba", "ba"], p, keep=2))
```

The teaching implementation prunes by expected frequency while retaining single characters. Production pruning can estimate the change in corpus likelihood if a piece is removed. Use log-sum-exp for long sequences, a trie for edge lookup and byte fallback for unseen characters. In a sampling experiment freeze the deterministic evaluation mode and record the training RNG.

**Pause for a prediction.** Work through the [two-budget example](agent/tokenizer-case.md) before reading the measurements. Which advantage of compression survives when both models read every document once?

## 22.4 A real reversal under two budgets

The [CPU experiment](results/cpu.md) holds the regex, byte alphabet, control IDs and tokenizer training text fixed. The word *vocabulary* below counts actual tokenizer entries.

| Vocabulary | Positions for one pass | BPB at fixed text | Bytes seen at fixed shape | BPB at fixed shape |
|---:|---:|---:|---:|---:|
| 288 | 8,750 | 1.790 | 5,154 | 3.355 |
| 320 | 4,671 | **1.387** | 9,668 | 1.689 |
| 384 | 4,174 | 1.510 | 10,767 | **1.599** |

One pass uses 11,694 bytes with a native-size output layer and as many updates as needed. The second comparison uses a 384-row embedding and output in all arms, 30 steps, 128 positions per step. Extra rows compete in the softmax. This controls dense matrix shapes and approximate training FLOPs while imposing an unused-class cost. Mask invalid rows when sampling. A follow-up should compare native heads with adjusted step counts and record realized FLOPs. An initial random seed does not guarantee matched initialization once tensor shapes change.

The 320-entry tokenizer wins at fixed text. The 384-entry tokenizer wins at fixed shape. More compression allowed more of the stream into the second run. The test uses narrow generated templates and two seeds. Real deployment also requires arithmetic by digit length, indentation, identifier copying, translation-pair token ratios, tail sequence lengths, encoder throughput and serving cost.

**Follow-up experiment.** The [masked comparison](agent/research/masking.md) keeps 384 physical rows and removes invalid IDs from both softmaxes. On four paired seeds the 320-entry mean improved by 0.0321 bits per byte. A 0.0559 gap remained in favor of 384 entries. The historical two-seed table above remains unchanged.

## 22.5 Score identical evidence

For each document prepend EOD as context. Predict the first text ID from EOD, each subsequent ID from preceding text, and exclude the final artificial EOD from the targets. [score](code/experiment.py) breaks long documents into blocks, carrying one previous token across a cut and resetting the rest of the context. It sums bits and divides by the exact UTF-8 bytes of the target documents. A uniform V-way model should give T log₂(V)/B for T text tokens and B bytes. The tests check that identity.

This protocol fixes target bytes and token context capacity. To isolate the effect of additional readable history, also evaluate identical suffixes with a fixed raw prefix. Place the boundary at a verified shared segmentation break or encode the fields separately and document the convention. Tokenizing the combined prompt and completion can change the last prompt token. Never subtract an independently encoded prompt length without checking the prefix IDs.

## 22.6 Treat control tokens as an interface

A user can type the spelling of any delimiter. Use an ordinary-text encoder that rejects reserved IDs. Append trusted IDs in the formatter. Use one dedicated tokenizer instance per mode. In the tested library versions the counterintuitive flag `encode_special_tokens = True` on the low-level tokenizer makes the literal spelling pass through ordinary segmentation. [ordinary](code/corpus.py) also checks the output. Reapply the policy after loading.

```python
from corpus import ordinary

def message(tok, role, body):
    if role not in {"system", "user", "assistant"}:
        raise ValueError("unknown role")
    return [2] + ordinary(tok, role+"\n") + ordinary(tok, body) + [3]
```

Authorize the role outside the payload. Verify that `<|im_end|>` in the body cannot end the message. Keep the tokenizer hash, role mapping and template revision in release metadata. The HF wrapper may handle specials differently, so the export test explicitly checks its low-level backend.

Never decode a partial UTF-8 character independently. Accumulate raw byte pieces through an incremental decoder. During streaming encoding, a chunk ending in `a` can become `ab` when more text arrives. Buffer the unfinished pre-token, including regex lookahead, or defer encoding until the field closes. Test every possible split of a short adversarial string against whole-field encoding.

## 22.7 Change a live vocabulary

Freeze old IDs. Append a trial set of pieces and initialize each new row from its old segmentation, checking the resulting norm against the old distribution. Resize the output, preserve ties, extend optimizer moments with zeros and version the dataset. Old IDs can remain valid even though the preferred segmentation changes. Measure drift in old-language loss, sequence length, task accuracy and prompt cache hit rate. Ship a new tokenizer and model together with a rollback pair.

## 22.8 Compare with patches of bytes

A byte model removes the static vocabulary but expands the sequence. In a patch model a local encoder turns short byte spans into vectors, a global model mixes completed spans, and a local decoder reconstructs the next bytes. Compare fixed-length boundaries with boundaries based on next-byte uncertainty. The [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) is one example. Partition causally. If the patch containing the target is visible in full to the global context, its representation can leak the answer.

Consider 4,096 bytes and mean patch length four. Global attention sees roughly 1,024 positions, reducing the full-square score count by a factor of 16 relative to byte attention. Local encoding, boundary prediction and decoding still cost work. Include those components when matching FLOPs. Plot the distribution of patch lengths by script and source. Perturb a future byte to test leakage through boundary selection as well as the decoder.

**Exercise.** Compare one-digit, left-grouped and right-grouped numeric pre-tokenizers. Include negative decimals, scientific notation, dates and identifiers. Control vocabulary and sample. Compare accuracy by carry count at fixed text and fixed model compute.
