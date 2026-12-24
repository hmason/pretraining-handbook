"""CPU comparative lab. Prints one JSON record per run."""
import json
import math
import random
import time
import hashlib
import torch
from torch.nn import functional as F
from architectures import Tiny
from corpus import fixture, ordinary, fit


@torch.no_grad()
def score(model, tok, docs, context=32):
    """Each document begins with EOD context. Score every text token exactly once."""
    was_training = model.training
    model.eval()
    stats = []
    device = next(model.parameters()).device
    for text in docs:
        ids = [0] + ordinary(tok, text)
        total = 0.
        for i in range(1, len(ids), context):
            a = torch.tensor(ids[i-1:i+context], device=device)[None]
            logits = model(a[:, :-1])
            if isinstance(logits, tuple):
                logits = logits[0]
            total += F.cross_entropy(logits[0].float(), a[0,1:], reduction="sum").item()
        stats.append((total/math.log(2), len(text.encode())))
    model.train(was_training)
    return sum(x for x,_ in stats)/sum(y for _,y in stats), stats


def run(kind, tok, texts, seed, steps=30, copies=1, width=32, capacity=None,
        *, validation=None, groups=None, mask=False, channel=None, norm="layer", loops=None,
        lr=.003, details=False):
    torch.manual_seed(seed)
    vocab = tok.get_vocab_size()
    if capacity is not None and capacity < vocab:
        raise ValueError("vocabulary exceeds capacity")
    model = Tiny(capacity or vocab, kind, width, valid_vocab=vocab if mask else None,
                 channel=channel,norm=norm,loops=loops)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    stream = torch.tensor([i for doc in texts for i in ordinary(tok,doc)+[0]])
    if copies > 1:
        if not steps or (steps*128) % copies:
            raise ValueError("copies must divide the position budget")
        stream = stream[:steps*128//copies].repeat(copies)
    consumed = stream if not steps else stream[:128*steps]
    if steps and len(consumed)!=128*steps:
        raise ValueError("training stream too short for this budget")
    raw_bytes = len(tok.decode(consumed.tolist()).encode())
    start = time.perf_counter()
    count = 0
    # Pad only the last partial window. EOD supplies first context.
    ids = F.pad(stream, (1, (-len(stream))%32), value=0)
    targets = F.pad(stream, (0, (-len(stream))%32), value=-100).view(-1,32)
    xs = ids[:-1].view(-1,32)
    for i in range(steps or math.ceil(len(xs)/4)):
        rows = (torch.arange(4)+4*i)%len(xs) if steps else slice(4*i,4*i+4)
        y = targets[rows]
        count += int((y!=-100).sum())
        logits = model(xs[rows])
        loss = F.cross_entropy(logits.flatten(0,1), y.flatten())
        for balance,z in model.routing:
            loss = loss + .01*balance + .001*z
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {i}")
        opt.zero_grad()
        loss.backward()
        opt.step()
    elapsed = time.perf_counter()-start
    val = validation if validation is not None else [fixture(i) for i in range(500,540)]
    bpb, stats = score(model, tok, val)
    if details:
        groups = groups or ["all"]*len(val)
        if len(groups)!=len(stats):
            raise ValueError("one group required per document")
        slices = {}
        for group in sorted(set(groups)):
            pairs = [pair for name,pair in zip(groups,stats) if name==group]
            slices[group] = sum(x for x,_ in pairs)/sum(y for _,y in pairs)
        extra = dict(doc_scores=stats, by_group=slices)
    else:
        extra = dict(slices=[round(sum(x for x,y in stats[j::2]) /
                           sum(y for x,y in stats[j::2]),5) for j in range(2)])
    return dict(kind=kind, seed=seed, width=width, bytes=raw_bytes, params=sum(p.numel() for p in model.parameters()),
                vocab=tok.get_vocab_size(), tokens=count, seconds=round(elapsed,4),
                bpb=round(bpb,5), **extra,
                stream=hashlib.sha256(consumed.numpy().tobytes()).hexdigest())


def suite():
    base = [fixture(i) for i in range(256)]
    tok = fit(base,320)
    for seed in [11,22]:
        for kind in "dense gqa mqa latent window sparse moe selective delta hybrid loop".split():
            for width in (32,64):
                yield dict(study="architecture", **run(kind,tok,base,seed,width=width))
        for v in (288,320,384):
            candidate = fit(base,v)
            for steps in (0,30):
                yield dict(study="fixed_shape" if steps else "fixed_text",
                           **run("dense",candidate,base,seed,steps,capacity=384 if steps else None))
        for broad in (False,True):
            pool = [fixture(i,broad) for i in range(256)]
            random.Random(seed).shuffle(pool)
            for repeat in (1,2):
                yield dict(study="mixture", broad=broad, repeat=repeat,
                           **run("dense",tok,pool,seed,30,repeat))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for row in suite():
        print(json.dumps(row), flush=True)
