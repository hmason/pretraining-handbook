## Chapter 15 — Tokenizer design from first principles

A tokenizer is a compression scheme that the model has to live inside. It decides how many positions a document takes, how big the embedding and output layers are, and what the model can see: whether it reads digits one at a time, whether “ the” and “The” are related, whether a language is cheap or expensive. Chapter 4 shows how to train a standard tokenizer and pack data with it. This chapter is for building one from scratch: the pieces, the algorithms, the conventions most production tokenizers share, how to judge one, and where the field is heading.

The short version: use bytes as the base alphabet so nothing is ever unknown, and split text with a pre-tokenization regex before learning merges. Learn the merges with BPE, or with unigram if you want sampling. Keep control IDs out of ordinary encoding. Judge every design by bits per byte from a small model trained with it, never by loss per token.

### 15.1 The pipeline

The following five stages describe the interface used here. Some algorithms combine stages or omit normalization.

| Stage | What it does | Typical choice | Lossless? |
| --- | --- | --- | --- |
| 1. Normalize | Rewrite the string before anything else | NFC, or nothing | NFC can change the original bytes. NFKC, lowercasing, accent-stripping: no |
| 2. Pre-tokenize | Split into chunks that merges may not cross | A Unicode-aware regex (15.4) | Yes: chunks concatenate back to the input |
| 3. Segment | Turn each chunk into token ids | BPE, unigram or WordPiece (15.3) | Yes with a byte base; no with an `<unk>` token |
| 4. Post-process | Add special tokens around the result | End-of-document; chat-role markers | Yes: specials are dropped or rendered on decode |
| 5. Decode | Map ids to bytes, join, decode UTF-8 | Byte-level lookup | Yes, for any sequence the encoder produced |

Two properties matter more than any others. **Losslessness**: `decode(encode(x)) == x` for every supported string in byte-exact mode. In normalized mode the right side is the declared canonical form. **Determinism**: a pinned deterministic encoder must reproduce the same IDs on every supported machine. Sampling during training is an explicit exception. Everything downstream (packed token streams, checkpoints, reported losses) is only meaningful if both hold.

### 15.2 The base alphabet: bytes, code points or graphemes

The base alphabet is the set of symbols the tokenizer starts from, before any merges.

- **Unicode code points** (about 150,000 assigned) are what most people mean by characters. Too many to use as a base vocabulary, and still not closed: new emoji and scripts arrive yearly. Character-level tokenizers that start here need an `<unk>` token, or **byte fallback** (Llama 2’s SentencePiece setup), which spells any rare character as its UTF-8 bytes.
- **Bytes** (exactly 256) are closed and complete: any UTF-8 string is a byte sequence, so a byte-level tokenizer can encode anything with no unknown token. UTF-8 spends 1 byte on ASCII, 2 on most accented Latin, Greek, Cyrillic, Hebrew and Arabic, 3 on most CJK and Indic scripts, and 4 on emoji. Merges then rebuild characters and words from bytes. This is the GPT-2 design, used by most current models.
- **Grapheme clusters** (what a reader perceives as one character, such as a letter with combining accents, or a family emoji built from several code points) are the right unit for some text processing, but no major LLM tokenizer uses them as a base.

Use bytes. The only cost is that a token can be a partial character, so a decoder that streams tokens to a user must buffer until the bytes form valid UTF-8.

**Normalization.** Apply NFC (canonical composition), or nothing. NFC makes “é” typed as one code point and “é” typed as e + combining accent the same, without changing meaning. Avoid NFKC for general models: it rewrites ligatures, full-width characters, superscripts and some mathematical symbols, which destroys information in code, math and East Asian text. Never lowercase.

### 15.3 Segmentation algorithms

Three algorithms cover almost every tokenizer in use. All three learn a vocabulary from a sample of text. They differ in how they build it, and in how they encode new text with it.

**Byte-pair encoding (BPE).** Sennrich et al. (2016) applied it to subwords; GPT-2 (2019) made it byte-level. Start from the 256 bytes. Count every adjacent pair of symbols in the training sample, merge the most frequent pair into a new symbol, and repeat until the vocabulary is full. The learned artefact is an ordered list of merges. To encode, apply the merges in the order they were learned. BPE is simple, fast, and deterministic. It is the default.

**WordPiece** (BERT). Like BPE, but it chooses the merge that most increases the likelihood of the training data: score(a, b) = count(ab) ÷ (count(a) × count(b)). It encodes greedily, longest match first, from the left. It is mostly found in encoder models now.

**Unigram language model** (Kudo, 2018). It works in the opposite direction. Start from a large candidate vocabulary, give every token a probability, and fit those probabilities with EM. Then repeatedly remove the tokens whose loss would hurt the training likelihood least, until the vocabulary reaches its target size. Encoding picks the most probable segmentation with Viterbi. Because the model is probabilistic, it can also *sample* segmentations (**subword regularization**), so the model sees “unbelievable” split several ways in training, which improves robustness.

| | BPE | WordPiece | Unigram LM |
| --- | --- | --- | --- |
| Builds vocabulary | Bottom-up: merge most frequent pair | Bottom-up: merge highest likelihood gain | Top-down: prune lowest-value tokens |
| Encodes by | Replaying merges in rank order | Greedy longest match | Viterbi best path (or sampling) |
| Segmentations per string | One | One | One best, many possible |
| Used in | GPT-2 to GPT-4o, Llama 3, most decoder LLMs | BERT and its descendants | T5, ALBERT, many multilingual models (via SentencePiece) |

**SentencePiece** is a library, not an algorithm. It implements BPE and unigram and treats the input as a raw stream, with spaces encoded as a visible symbol (▁), so no language-specific pre-splitting is assumed. That is why it is popular for languages without spaces between words.

### 15.4 Pre-tokenization: the regex that shapes everything

Before learning or applying merges, byte-level tokenizers split text into chunks with a regular expression, and merges never cross chunk boundaries. This one step encodes most of a tokenizer’s linguistic assumptions. GPT-2’s pattern:

```
'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

Read it alternative by alternative: English contractions; a run of letters with at most one leading space; a run of digits; a run of punctuation; whitespace not followed by a non-space; any remaining whitespace. Four conventions follow from it, and every newer pattern revisits them.

- **The leading space belongs to the word.** “ the” and “the” are different tokens. Text then decodes by plain concatenation, and the common case, a word after a space, costs one token. The price: the same word has two or more forms (“the”, “ the”, “The”, “ The”), each with its own embedding.
- **Letters, digits and punctuation never merge with each other.** Without this, BPE learns tokens like “dog.” and “dog!” and wastes vocabulary on combinations.
- **Digits.** GPT-2 merges runs of digits freely, so numbers split arbitrarily: “1234” and “1235” can share no tokens. Two better conventions are in use: one token per digit (Llama 1–2, PaLM), or groups of at most three digits (`\p{N}{1,3}` in GPT-4’s cl100k_base and in Llama 3). Grouping from the right, so that tokens align with thousands, measurably helps arithmetic (Singh & Strouse, 2024). If your models must handle numbers, decide this deliberately.
- **Whitespace runs.** GPT-2 leaves runs of spaces mostly unmerged, which is very costly for indented code. Later patterns let whitespace and newlines form their own tokens.

GPT-4’s cl100k_base pattern, as `tiktoken` ships it, makes contractions case-insensitive, lets one non-letter character lead a word, caps digit groups at three and keeps newlines apart:

```
'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s
```

Copy patterns from the library you will use (`tiktoken`’s `_pat_str`, or the `pre_tokenizer` in a Hugging Face `tokenizer.json`) rather than retyping them. A one-character difference changes every token stream.

### 15.5 BPE from scratch

A complete byte-level BPE trainer, encoder and decoder in about 50 lines. It is slow (every merge rescans all pairs), so use it to learn, test ideas, and check a production implementation against, not to tokenize billions of tokens. It needs the `regex` package for `\p{L}`.

```python
import regex as re
from collections import Counter

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new); i += 2
        else:
            out.append(ids[i]); i += 1
    return tuple(out)

def train_bpe(texts, vocab_size, specials=("<|endofdocument|>",)):
    words = Counter()                                  # pre-token (as bytes) -> count
    for text in texts:
        for w in PAT.findall(text):
            words[tuple(w.encode("utf-8"))] += 1
    vocab = {i: bytes([i]) for i in range(256)}        # ids 0-255 are the raw bytes
    merges = {}                                        # (a, b) -> new id; id order = rank
    while len(vocab) < vocab_size - len(specials):
        pairs = Counter()
        for w, c in words.items():
            for p in zip(w, w[1:]):
                pairs[p] += c
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))  # deterministic tie-break
        new = len(vocab)
        merges[best] = new
        vocab[new] = vocab[best[0]] + vocab[best[1]]
        words = Counter({merge(w, best, new): c for w, c in words.items()})
    for s in specials:
        vocab[len(vocab)] = s.encode("utf-8")
    return vocab, merges

def encode(text, merges):
    ids = []
    for w in PAT.findall(text):
        t = tuple(w.encode("utf-8"))
        while len(t) > 1:                              # apply the lowest-rank merge first
            pair = min(zip(t, t[1:]), key=lambda p: merges.get(p, float("inf")))
            if pair not in merges:
                break
            t = merge(t, pair, merges[pair])
        ids.extend(t)
    return ids

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
```

This round-trips accented Latin, CJK, emoji, whitespace runs and the empty string. Note two design points in it:

- **Training counts distinct pre-tokens, not positions.** A corpus of billions of words has only millions of distinct chunks, so the merge loop runs over a `Counter` of chunks weighted by frequency. Production trainers (Hugging Face `tokenizers`, SentencePiece) go further and update pair counts incrementally after each merge, instead of recounting.
- **Special tokens are never produced from text.** `encode` treats the literal string `<|endofdocument|>` as ordinary characters. The packer appends the special id itself (Chapter 4.4). This is a safety property, not a detail: if user text can produce a control token, users can forge document boundaries or chat roles.

To go from here to production: train with `tokenizers`, as in Chapter 4.2, and compare against a reference loaded with the same byte mapping, regex, reserved IDs and ranked merges. The teaching alphabet uses byte 0 at ID 0. Never feed its output directly to the Chapter 4 packer. For encoding at scale, `tiktoken` and `tokenizers` are both Rust underneath, and both are fast enough for billions of tokens on a workstation CPU.

### 15.6 Conventions worth following

These are the decisions that matter later, usually after it is too late to change them.

- **Special tokens.** At minimum, an end-of-document token (Chapter 4). Reserve more at the start or end of the vocabulary now, unused: chat roles (`<|user|>`, `<|assistant|>`), tool calls, fill-in-the-middle markers for code (prefix, suffix, middle), and modality markers. Llama 3 reserves 256 such slots. Adding a token after pre-training means resizing the embedding and training the new row from nothing.
- **Vocabulary size.** Round it to a multiple of 128 so the embedding and output matmuls tile cleanly (Chapter 5.6). Through 65,536 entries, token streams fit in `uint16` and take half the disk and memory bandwidth of `uint32`.
- **No unknown token.** Byte-level, or byte fallback. An `<unk>` silently destroys information.
- **Stable ids.** Never reorder or reuse ids. Version and hash the tokenizer file, and pin the hash in every run config (Chapter 9.1).
- **Deduplicate before training the tokenizer.** A string repeated thousands of times in the tokenizer’s sample becomes a token. If that string is rare in the model’s training data, the token’s embedding stays near its random initialization: an **under-trained (“glitch”) token** that makes the model behave erratically when it appears. Find them after training by counting each token’s frequency in the packed training stream, and by looking for embeddings with unusually small norms (Land & Bartolo, 2024).
- **Train the tokenizer on the mixture you will train the model on**, in roughly the same proportions, including code and every language you care about (Chapter 4.2).
- **Ship it in a standard format.** Hugging Face `tokenizer.json` or a `tiktoken` BPE file, so evaluation tools and inference servers can load it unmodified.

### 15.7 Measuring a tokenizer

A tokenizer is good if models trained with it reach lower loss for the same compute. Compression is the first proxy for that; small-model training is the test.

Compression, measured on this machine on two held-out texts: the prose of Chapters 0–9 of this book (33 KB, code blocks removed) and the project’s Python source (34 KB). The fiction tokenizer is the 32K BPE from Chapter 4, trained only on fiction.

| Tokenizer | Vocabulary | Technical prose (bytes/token) | Python code (bytes/token) |
| --- | --- | --- | --- |
| GPT-2 | 50K | 3.63 | 2.23 |
| cl100k_base (GPT-4) | 100K | 3.86 | 4.02 |
| o200k_base (GPT-4o) | 200K | 3.87 | 3.98 |
| Fiction-only BPE (Chapter 4) | 32K | 3.31 | 2.79 |

These two small samples show similar compression from cl100k and o200k. GPT-2 and cl100k also differ in regex, vocabulary and training mix. To isolate a cause, change one factor at a time (Chapter 22).

Metrics to compute for any candidate, on held-out text from every domain and language you care about:

| Metric | Definition | Use |
| --- | --- | --- |
| Bytes per token | UTF-8 bytes ÷ tokens | Compression; higher means shorter sequences |
| Fertility | Tokens ÷ words (or ÷ characters for unspaced scripts) | Per-language comparison |
| Parity | Tokens for a text ÷ tokens for its translation in a reference language | Fairness: some languages cost several times more per sentence (Petrov et al., 2023) |
| Vocabulary use | Share of ids that appear in held-out text | Wasted or under-trained entries |
| Bits per byte from a trained model | Total nats ÷ ln 2 ÷ total bytes | The real test: lower is better |

The real test is the last row. Train two or three small models (30–100M parameters) with each candidate tokenizer, under two protocols, fixed training text and fixed compute. Score identical held-out bytes in both. Compare their validation loss in bits per byte. Loss per token is meaningless across tokenizers: a tokenizer with longer tokens has higher loss per token and may still be better.

### 15.8 Tokenizer and architecture

The tokenizer and the model are designed together.

- **Parameters.** The embedding and output layers hold V × d parameters each (once if tied). At d = 1,024, a 32K vocabulary is 33.5M parameters; a 200K vocabulary is 205M, which would be most of a 300M model. Larger models can afford larger vocabularies, and research on vocabulary scaling finds that they should have them (Tao et al., 2024).
- **Compute.** The output projection costs 2 × V × d FLOPs per token in the forward pass, and the softmax over V comes on top. At small d and large V this becomes a noticeable share of each step; fused cross-entropy kernels (Chapter 8.3) help.
- **Sequence length.** Better compression means fewer positions per document. Each position costs the full forward pass, plus attention that grows with length, so 10% better compression is roughly 10% more text per FLOP and 10% more text per context window.
- **What the model can see.** A model can’t easily count the letters in a word it only sees as one token, and can’t do column arithmetic on numbers split arbitrarily. Character-level and digit-level choices trade sequence length for these abilities.
- **Changing the tokenizer of a trained model** is possible but costly. To add tokens, initialize each new embedding as the mean of the embeddings of the tokens it replaces, then continue training. Full tokenizer transfer, re-learning embeddings for a new vocabulary, is an active research area (Minixhofer et al., 2024).

### 15.9 Where the field is going

Subword tokenization is a practical compromise, and it has well-known flaws: it is fixed before training, uneven across languages, and opaque to spelling and arithmetic. These are the main directions people are working on. They are cited from memory: check each against the papers before building on it.

- **Byte-level models, no tokenizer.** ByT5 (2021) trains directly on bytes, at the cost of much longer sequences. MEGABYTE (2023) groups bytes into fixed-size patches, with a large model over patches and a small model within them.
- **Learned, dynamic segmentation.** The Byte Latent Transformer (Meta, 2024) groups bytes into patches of varying length, starting a new patch where a small byte-level model finds the next byte hard to predict. Easy text gets long patches, hard text short ones. It reports matching BPE-tokenized models at equal compute, with better robustness to noisy input. H-Net (2025) learns the chunking end to end inside the network, in a hierarchy. These designs remove the tokenizer as a separate artefact.
- **Larger units than words.** SuperBPE (2025) lets late merges cross spaces, so common multi-word phrases become single tokens. It reports substantially shorter sequences and better downstream scores at equal model size.
- **Better number handling.** Digit-level and right-aligned grouping (15.4), and positional schemes designed around digits.
- **Multi-token prediction.** Predicting several next tokens at once from shared hidden states (Gloeckle et al., 2024) changes what the output layer and vocabulary are for, and speeds up inference.
- **Fairer multilingual vocabularies.** Vocabularies sized and sampled so that every target language costs a similar number of tokens per sentence.
- **Shared vocabularies across modalities.** Image, audio and video encoded as discrete codes (VQ codebooks, neural audio codecs) in the same id space as text, so one model reads and writes all of them.

For new-architecture work, the practical lesson is to treat the tokenizer as part of the architecture. Put it in the ablation: compare models trained with different tokenizers in bits per byte at equal FLOPs (Chapter 14.5), and expect some of the next large gains to come from removing the fixed tokenizer altogether.

### 15.10 Design checklist

- [ ] Base alphabet is bytes (or byte fallback); no `<unk>`
- [ ] Normalization is NFC or none; no lowercasing, no NFKC
- [ ] Pre-tokenization regex chosen deliberately: leading spaces, digit grouping, whitespace and newlines
- [ ] Trained on a deduplicated sample of the real training mixture, in its proportions
- [ ] Special tokens defined and reserved for future use; none producible from plain text
- [ ] Vocabulary a multiple of 128; at most 65,536 if `uint16` streams matter
- [ ] Round-trip tests pass on hard strings (Chapter 4.2), and a from-scratch encoder agrees with the production one
- [ ] Compression and parity measured per domain and language
- [ ] Bits per byte compared against an existing tokenizer with small models at equal FLOPs
- [ ] Under-trained tokens checked after the first model is trained
- [ ] File hashed, versioned and pinned in every run config

### Exercises

1. Implement the BPE trainer in 15.5, train it on 10 MB of text, and compare its bytes per token with the `tokenizers` library's at the same vocabulary size.
2. Change one pre-tokenization rule (for example, split digits one by one instead of in groups of up to three) and measure the effect on a 20M model's loss on arithmetic text.
3. After training a small model, list the vocabulary entries that occurred fewer than 100 times in its training data, and check how the model behaves when prompted with them.

**Advanced lab** · [22 · Build, compare and ship a tokenizer](22-tokenizer-engineering.md)
