"""Bounded output shards for an ordered, replayable source. A small POSIX example."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
from corpus import ordinary, fit, digest, fixture
from tokenizers import Tokenizer


def publish(path, content):
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def build(root, records, tokenizer, limit=10000, fail_after=None):
    """records yields (stable id, source, text). Replay in identical order for retry."""
    root.mkdir(parents=True,exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer))
    entries, batch, count = [], [], 0
    def flush():
        payload = b"".join(batch)
        sha = hashlib.sha256(payload).hexdigest()
        path = root/(sha+".jsonl")
        if not path.exists() or digest(path)!=sha:
            publish(path,payload)
        entries.append(dict(file=path.name,sha256=sha,tokens=count,documents=len(batch)))
        batch.clear()
        if len(entries)==fail_after:
            raise InterruptedError("simulated failed build")
    for uid,source,text in records:
        ids = ordinary(tok,text)+[0]
        if len(ids)>limit:
            raise ValueError("split oversize records with parent offsets first")
        if count+len(ids)>limit:
            flush()
            count = 0
        row = dict(id=uid,source=source,raw_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   offset=count,ids=ids)
        batch.append((json.dumps(row,sort_keys=True)+"\n").encode())
        count += len(ids)
    if batch:
        flush()
    manifest = dict(transform="ordinary-v1",tokenizer_sha256=digest(tokenizer),shards=entries)
    publish(root/"index.json",json.dumps(manifest,sort_keys=True).encode())
    return manifest


def read(root, cursor=0):
    """Resume by global position. Yield (source id, position within record, token id)."""
    for entry in json.loads((root/"index.json").read_text())["shards"]:
        if entry["tokens"]<=cursor:
            cursor -= entry["tokens"]
            continue
        path = root/entry["file"]
        if digest(path)!=entry["sha256"]:
            raise ValueError("shard digest")
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                for i,token in enumerate(row["ids"]):
                    if cursor:
                        cursor -= 1
                    else:
                        yield row["id"],i,token


def best_fit(lengths, capacity):
    """Small offline oracle. Return document indices in each bin."""
    bins, free = [], []
    for i in sorted(range(len(lengths)),key=lambda i:-lengths[i]):
        n = lengths[i]
        if not 0<n<=capacity:
            raise ValueError("bad length")
        choices = [(r,j) for j,r in enumerate(free) if r>=n]
        if not choices:
            bins.append([])
            free.append(capacity)
        j = min(choices)[1] if choices else len(free)-1
        bins[j].append(i)
        free[j] -= n
    return bins


def demo(root):
    records = [(i,"code" if i%2 else "prose",fixture(i)) for i in range(100)]
    path = root/"tokenizer.json"
    fit([r[2] for r in records]).save(str(path))
    try:
        build(root,records,path,128,2)
    except InterruptedError:
        assert not (root/"index.json").exists()
    m = build(root,records,path,128)
    stream = list(read(root))
    assert list(read(root,139))==stream[139:]
    bad = root/m["shards"][0]["file"]
    bad.write_bytes(b"corrupt")
    try:
        list(read(root))
    except ValueError:
        pass
    else:
        raise AssertionError("corruption missed")
    assert build(root,records,path,128)==m and list(read(root))==stream
    assert best_fit([6,6,4,4],10)==[[0,2],[1,3]]
    print(len(m["shards"]),"verified shards, interruption, cursor and corruption checks passed")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        demo(Path(tmp))
