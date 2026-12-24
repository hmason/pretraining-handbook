"""Traceable CPU references. Input to indexed_bpe is already split into chunks."""
import heapq
from collections import Counter, defaultdict
import math


def indexed_bpe(chunks, rounds):
    counts = Counter(tuple(x.encode()) for x in chunks)
    words = list(counts)
    weights = list(counts.values())
    freq = Counter()
    owners = defaultdict(set)
    heap = []

    def update(i, sign):
        for p, n in Counter(zip(words[i], words[i][1:])).items():
            freq[p] += sign * weights[i] * n
            if sign > 0:
                owners[p].add(i)
            else:
                owners[p].remove(i)
            if freq[p]:
                heapq.heappush(heap, (-freq[p], -p[0], -p[1]))

    for i in range(len(words)):
        update(i, 1)
    trace = []
    while heap and len(trace) < rounds:
        negative, a, b = heapq.heappop(heap)
        pair = (-a, -b)
        if freq[pair] != -negative:
            continue
        for i in list(owners[pair]):
            update(i,-1)
            w, new, j = words[i], [], 0
            while j < len(w):
                if w[j:j+2] == pair:
                    new.append(256 + len(trace))
                    j += 2
                else:
                    new.append(w[j])
                    j += 1
            words[i] = tuple(new)
            update(i,1)
        trace.append(pair)
    return trace


def unigram(text, probs, sample=None):
    """Exact path sum for short strings. Supply random.Random to sample a path."""
    n = len(text)
    edges = [[(i+len(w), w, p) for w,p in probs.items() if w and text.startswith(w,i)]
             for i in range(n)]
    f, b, best = [0.]*(n+1), [0.]*(n+1), [(-math.inf, []) for _ in range(n+1)]
    f[0] = b[n] = 1.
    best[0] = (0., [])
    for i, row in enumerate(edges):
        for j,w,p in row:
            f[j] += f[i]*p
            best[j] = max(best[j], (best[i][0]+math.log(p), best[i][1]+[w]))
    if not f[n]:
        raise ValueError("uncovered text or probability underflow")
    expected = Counter()
    for i in reversed(range(n)):
        for j,w,p in edges[i]:
            b[i] += p*b[j]
            expected[w] += f[i]*p*b[j]/f[n]
    path = best[n][1]
    if sample:
        path, i = [], 0
        while i < n:
            row = edges[i]
            i,w,_ = sample.choices(row, [p*b[j] for j,w,p in row])[0]
            path.append(w)
    return f[n], expected, path


def em(texts, probs, keep):
    counts = Counter()
    for text in texts:
        counts.update(unigram(text, probs)[1])
    singles = {w for w in probs if len(w)==1}
    if keep < len(singles):
        raise ValueError("cannot drop required alphabet")
    ranked = [w for w,_ in counts.most_common() if w not in singles]
    kept = sorted(singles.union(ranked[:keep-len(singles)]))
    z = sum(counts[w]+1e-9 for w in kept)
    return {w:(counts[w]+1e-9)/z for w in kept}
