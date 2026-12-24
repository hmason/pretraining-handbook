"""Small redistributable fixture, separate ordinary/control paths and verified shards."""
from pathlib import Path
import hashlib
import json
import os
import unicodedata
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

SPECIAL = ["<|endofdocument|>", "<|padding|>", "<|im_start|>", "<|im_end|>",
           "<|prefix|>", "<|suffix|>", "<|middle|>", "<|tool|>"]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ordinary(tok, text):
    tok.encode_special_tokens = True
    ids = tok.encode(text, add_special_tokens=False).ids
    if any(i < len(SPECIAL) for i in ids) or tok.decode(ids) != text:
        raise ValueError("control injection or lossy text")
    return ids


def fit(texts, size=320):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(iter(texts), trainers.BpeTrainer(
        vocab_size=size, show_progress=False, special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def verify_tokenizer(path, vocab, expected):
    if not expected or digest(path) != expected:
        raise ValueError("tokenizer digest mismatch")
    tok = Tokenizer.from_file(str(path))
    if [tok.token_to_id(s) for s in SPECIAL] != list(range(len(SPECIAL))):
        raise ValueError("reserved ids")
    if set(tok.get_vocab().values()) != set(range(vocab)):
        raise ValueError("use the actual vocabulary size")
    ordinary(tok, " ".join(SPECIAL))
    return tok


def verify(directory, vocab):
    root = Path(directory)
    m = json.loads((root / "manifest.json").read_text())
    if vocab != m["vocab"]:
        raise ValueError("manifest vocabulary")
    tok = verify_tokenizer(root / "tokenizer.json", vocab, m["tokenizer_sha256"])
    for split in ("train", "val"):
        path = root / (split + ".bin")
        if digest(path) != m[split + "_sha256"]:
            raise ValueError(f"{split} digest mismatch")
        arr = np.memmap(path, mode="r", dtype="<u2")
        if len(arr) != m[split + "_tokens"] or arr.max() >= vocab:
            raise ValueError("invalid token stream")
        if sum(np.count_nonzero(arr[i:i+1000000] == 0)
               for i in range(0, len(arr), 1000000)) != m[split + "_documents"]:
            raise ValueError("document count")
    return tok


def fixture(i, broad=True):
    if broad and i % 2:
        return f"def delta_{i}(x):\n    return x - {i % 13}  # Δ\n"
    return f"At gate {i}, the pilot found {i % 7} maps. 夜の港 ⚓\n"


def pack(root, train, val, size=320):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    tok = fit(train, size)
    path = root / "tokenizer.json"
    tok.save(str(path))
    m = dict(tokenizer_sha256=digest(path), vocab=tok.get_vocab_size())
    if m["vocab"] > 65536:
        raise ValueError("uint16 only")
    for split, texts in (("train", train), ("val", val)):
        path = root / (split + ".bin")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            for text in texts:
                np.asarray(ordinary(tok, text) + [0], dtype="<u2").tofile(f)
        os.replace(tmp, path)
        m[split + "_sha256"] = digest(path)
        m[split + "_tokens"] = path.stat().st_size // 2
        m[split + "_documents"] = len(texts)
        m[split + "_bytes"] = sum(len(x.encode()) for x in texts)
    (root / "manifest.json").write_text(json.dumps(m, indent=2))
    verify(root, m["vocab"])
    return m


def inspect(records, held, k=4, stride=1):
    """Audit normalized word shingles without changing training text."""
    seen = set()
    def words(s):
        return unicodedata.normalize("NFC", s).casefold().split()
    index = {tuple(w[j:j+k]) for s in held for w in [words(s)] for j in range(len(w)-k+1)}
    for uid, raw in records:
        w = words(raw)
        hits = sum(tuple(w[j:j+k]) in index for j in range(0, len(w)-k+1, stride))
        reason = "empty" if not w else "duplicate" if tuple(w) in seen else "review" if hits else "keep"
        seen.add(tuple(w))
        yield uid, reason, hits


if __name__ == "__main__":
    import sys
    print(pack(sys.argv[1], [fixture(i) for i in range(400)],
               [fixture(i) for i in range(400, 440)]))
