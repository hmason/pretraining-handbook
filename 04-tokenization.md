## Chapter 4 — Tokenization

Train your own byte-level BPE tokenizer on a sample of your training mix, freeze it, and never change it mid-project. Every token stream, checkpoint and loss number depends on it, so pin its SHA-256 in every run config. This chapter is the practical recipe. Chapter 15 covers tokenizer design from first principles, for when you want to build or change one.

> **Reference machine.** The current runs use a 32,768-token byte-level BPE trained by `scale/train_tokenizer.py`, trained only on fiction; its SHA-256 is pinned in every run config.

### 4.1 Why byte-level BPE

Byte-level BPE starts from the 256 byte values, so any UTF-8 string encodes losslessly, with no unknown token. It then greedily merges the most frequent adjacent pairs until it reaches the target vocabulary. GPT-2, Llama 3 and most current models use a variant of it. Reusing an existing tokenizer (Llama 3's, or `o200k`) is also reasonable when your data is general web text; train your own when the domain differs (Chapter 15.7 shows how much coverage matters).

### 4.2 Training one

With Hugging Face `tokenizers`, the core is a few lines:

```python
from corpus import SPECIAL, ordinary  # run from code/
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(
    samples,  # a generator of text excerpts
    trainers.BpeTrainer(
        vocab_size=32768,
        special_tokens=SPECIAL,  # EOD 0, padding 1, six other controls
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save("tokenizer.json")
tok = Tokenizer.from_file("tokenizer.json")
for literal in SPECIAL:
    assert tok.decode(ordinary(tok, literal)) == literal
```

Practical points:

- **Sample, don't feed everything.** A few GB of text is plenty. Take a bounded number of documents per source and a random excerpt of each (4,096 characters works), so long books don't dominate.
- **Sample from the mix you'll train on**, in roughly its proportions. A tokenizer trained on English prose compresses code and other languages badly.
- **Reserve special tokens now**: end-of-document, padding, and a block of spare ids for chat roles and tools later (Chapter 15.6). Adding them after training means resizing the embedding.
- **Test round-trips** on hard strings: accents, curly quotes, emoji, CJK, runs of whitespace, and the special-token text itself. Assert that `decode(encode(x)) == x`, and that the literal string `<|endofdocument|>` inside a document does not turn into the special token.

### 4.3 Vocabulary size

| Vocabulary | Use | Trade-off |
| --- | --- | --- |
| 32K | Small models, one language or domain | Fits `uint16`; embeddings are a small share of parameters |
| 50–65K | GPT-2-style general English | Still fits `uint16` (max 65,535) |
| 100–256K | Multilingual and code (Llama 3: 128K) | Better compression, but the embedding dominates a small model and streams need `uint32` |

At 337M parameters and width 1,024, a 32K vocabulary's embedding is 33.5M parameters, 10% of the model; a 128K vocabulary would use 40% at a fixed 337M total, or about 31% with unchanged blocks. Measure compression as bytes per token on held-out text, and compare losses across tokenizers in **bits per byte**, never raw loss per token (Chapter 10.2).

### 4.4 Packing token streams

Tokenize every document, append the end-of-document token (id 0), concatenate, and write the result as one flat binary file of little-endian `uint16`:

```python
import numpy as np
ids = []
for doc in docs:
    ids.extend(ordinary(tok, doc))
    ids.append(0)  # <|endofdocument|>
np.asarray(ids, dtype="<u2").tofile("train.bin")
```

Use [corpus.py](code/corpus.py) to write both splits and the required manifest. Set the model vocabulary to the actual trained size. This loader supports IDs through 65,535. For larger vocabularies change the writer, reader, verifier and byte accounting together.

At 2 bytes per token, 6.23B tokens is 12.45 GB. For real corpora, tokenize in parallel shards with `multiprocessing` and concatenate after. Then write a `manifest.json` with token counts, document counts, the tokenizer hash, a SHA-256 of each `.bin`, and the UTF-8 byte count of the validation text (which bits per byte needs). The companion trainer verifies digests, vocabulary, document counts and token counts. The byte count is supplied by the packer. Pin the expected manifest digest independently (§9.1).

Shuffle documents before concatenating, so a training window rarely meets the same source twice in a row. The training loop then reads random fixed-length windows from the memory-mapped file (Chapter 7).

### 4.5 Document boundaries inside a window

Windows cross document boundaries, so a window can hold the end of one document and the start of the next. Two ways to handle it:

- **Concatenate and let attention cross the boundary.** The end-of-document token signals a boundary but leaves prior keys visible, and at short context (1–2K) the cost is small. This is the simplest option, and what the reference implementation does.
- **Mask attention within documents.** Each token attends only to earlier tokens of its own document. This removes noise from unrelated preceding text and matters more as context grows, especially during long-context training (Chapter 11.2), where most windows would otherwise mix several documents. With FlashAttention, pass cumulative sequence lengths (`flash_attn_varlen_func`) or use PyTorch FlexAttention with a document mask; the extra cost is small.

Relatedly, cutting long documents at window edges throws away cross-window context. "Best-fit" packing (Ding et al., 2024) bins whole documents into windows to reduce truncation, and reports gains on long-context and reading tasks. For a first run, concatenation is fine. For long-context work, use document masking.

### Exercises

1. Train 8K, 32K and 64K tokenizers on the same sample and measure bytes per token on held-out text from each source in your mix.
2. Write the round-trip test, including the special-token literal, and run it on 10,000 random documents.
3. Pack a corpus and write its manifest; then write the verifier that recomputes every hash and count.

**Advanced lab** · [22 · Build, compare and ship a tokenizer](22-tokenizer-engineering.md)
