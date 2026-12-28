"""Fixed-vocabulary TinyStories replication of ex101–104."""

from collections import Counter
import json
from pathlib import Path
from corpus import words
import resource
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from spaces import V, credit, margins, margin, embedding, no_copy, residuals
from joint import leading
from select_space import select

SOURCE = Path(__file__).resolve().parents[2] / "samples/data00.json"
PROBES = dict(
    material="window glass table wood",
    capability="bird fly fish swim",
    consequence="fall hurt eat full",
    location="fish water bird tree",
    emotion="gift happy loss sad",
    emotion2="present happy lost sad",
    capability2="dog bark cat meow",
    location2="boat water car road",
)
SIZES = (5000, 25000, 90000)


def stories():
    decoder = json.JSONDecoder()
    with SOURCE.open() as f:
        buf = ""
        while chunk := f.read(1 << 20):
            buf += chunk
            pos = 0
            while True:
                start = buf.find("{", pos)
                if start < 0:
                    buf = ""
                    break
                try:
                    row, pos = decoder.raw_decode(buf, start)
                except json.JSONDecodeError:
                    buf = buf[start:]
                    break
                yield words(row["story"].lower())


def load():
    rank = np.random.default_rng(105).permutation(100000)
    freq = Counter()
    for i, row in enumerate(stories()):
        if rank[i] < 5000:
            freq.update(row)
    assert i == 99999
    vocab = {w: i for i, (w, _) in enumerate(freq.most_common(V - 1), 1)}
    data = [None] * len(rank)
    for i, row in enumerate(stories()):
        data[rank[i]] = np.array([vocab.get(w, 0) for w in row], np.int16)
    return vocab, data


def sample(rows):
    rng = np.random.default_rng(105)
    bank = []
    local = []
    for i, row in enumerate(rows):
        if len(row) < 9:
            continue
        w = np.lib.stride_tricks.sliding_window_view(row, 9)
        w = w[(w[:, 7] != 0) & (w[:, 8] != 0)]
        if not len(w):
            continue
        w = rng.permutation(w)
        w = np.column_stack([w, np.full(len(w), i, np.int16)])
        bank.append(w[:10])
        local.append(pair(w))
    held = pair(rng.permutation(np.concatenate(bank)))
    same = np.concatenate(local)
    same = same[no_copy(same)]
    return held, same[rng.choice(len(same), min(15000, len(same)), replace=False)]


def pair(w):
    ordered = w[np.argsort(w[:, 7], kind="stable")]
    start = np.r_[0, np.flatnonzero(np.diff(ordered[:, 7])) + 1]
    ix = np.arange(len(w))
    take = ix[
        (ix - np.maximum.accumulate(np.where(np.isin(ix, start), ix, 0))) % 2 == 1
    ]
    pairs = np.stack([ordered[take - 1], ordered[take]], axis=1)
    return pairs[pairs[:, 0, 8] != pairs[:, 1, 8]]


def tally(rows, size):
    counts = np.zeros((size, size), np.int32)
    edge = counts.copy()
    lag = counts.copy()
    triples = []
    for start in range(0, len(rows), 1000):
        block = rows[start : start + 1000]
        for d in range(1, 9):
            a = np.concatenate([s[:-d] for s in block]).astype(np.int32)
            b = np.concatenate([s[d:] for s in block])
            np.add.at(counts, (a, b), 1)
            if d == 1:
                np.add.at(edge, (a, b), 1)
            if d == 2:
                np.add.at(lag, (a, b), 1)
                mid = np.concatenate([s[1:-1] for s in block])
                triples.append((a * size + mid).astype(np.int64) * size + b)
    keys = np.concatenate(triples)
    keys.sort()
    return counts + counts.T, edge, lag, keys


def normalize(x):
    return x / x.sum(1, keepdims=True).clip(1)


def change(keys, p, size):
    # Pool conditional successor shifts by middle word without a dense pair-by-word table.
    ab, starts, n = np.unique(keys // size, return_index=True, return_counts=True)
    a, b = divmod(ab, size)
    weights = sparse.csr_matrix((n.astype(float), (b, a)), shape=(size, size))
    total = np.asarray(weights.sum(1)).ravel().clip(1)
    out = np.zeros_like(p)
    for start in range(0, len(keys), 500000):
        block = keys[start : start + 500000]
        ids = (
            np.searchsorted(starts, np.arange(start, start + len(block)), side="right")
            - 1
        )
        np.add.at(out, (b[ids], block % size), n[ids] / (n[ids] + 8))
    out += np.bincount(b, weights=8 * n / (n + 8), minlength=size)[:, None] * p
    return (out - weights @ p) / total[:, None]


def operators(counts, edge, lag, keys):
    m = counts.sum(0).astype(float)
    ppmi = np.log(
        (counts * float(counts.sum()) / np.maximum(1, np.outer(m, m))).clip(1)
    )
    p = normalize(edge)
    shared = p @ p.T
    np.fill_diagonal(shared, 0)
    raw = dict(
        association=ppmi,
        next=p,
        lag2=normalize(lag),
        shared=shared,
        change=change(keys, p, len(p)),
    )
    for x in raw.values():
        x /= np.linalg.norm(x)
    return raw


def top(gram, k):
    vals, u = eigh(gram, subset_by_index=(len(gram) - k, len(gram) - 1))
    return u[:, ::-1], np.sqrt(vals[::-1])


def bases(ops):
    a = ops["association"]
    ref = top(a @ a.T, 64)
    gram = np.zeros_like(a)
    for t in ops.values():
        gram += t @ t.T
        gram += t.T @ t
    pool = top(gram, 128)
    closed, trace = select(pool, ops, 64)
    return dict(association=ref, joint=leading(pool), closed=closed), trace


def novel(keys, held, size):
    left = held[:, :, 6].astype(np.int64)
    ab = left * size + held[:, :, 7]
    triples = ab[:, :, None] * size + held[:, None, :, 8]
    pos = np.searchsorted(keys, triples).clip(max=len(keys) - 1)
    return (left != 0).all(1) & (keys[pos] != triples).all((1, 2))


def adjustment(keys, edge, held):
    size = len(edge)
    prefixes = held[:, :, 6].astype(np.int64) * size + held[:, :, 7]
    ab, rev = np.unique(prefixes.ravel(), return_inverse=True)
    lo, hi = np.searchsorted(keys, [ab * size, (ab + 1) * size])
    n = hi - lo
    rows = np.repeat(np.arange(len(ab)), n)
    ids = np.arange(len(rows)) + np.repeat(lo - n.cumsum() + n, n)
    mat = sparse.csr_matrix(
        (np.ones(len(ids)), (rows, keys[ids] % size)), shape=(len(ab), size)
    )
    return mat, ab, rev, n, normalize(edge)


def shift(emb, held, adj):
    mat, ab, rev, n, p = adj
    e = emb.copy()
    e[0] = 0
    delta = (mat @ e - n[:, None] * (p @ e)[ab % len(e)]) / (n[:, None] + 8)
    delta[ab < len(e)] = 0
    return 2 * margins(delta[rev].reshape(len(held), 2, -1), e[held[:, :, 8]])


def scores(emb, held, adj):
    g = []
    for i in range(0, len(held), 2000):
        g.append(margin(emb, held[i : i + 2000]))
    plain = np.concatenate(g)
    effect = shift(emb, held, adj)
    return dict(
        static=credit(plain),
        own=credit(plain + effect),
        exchanged=credit(plain - effect),
    )


def probes(emb, counts, vocab):
    result = {}
    for name, text in PROBES.items():
        words = text.split()
        missing = [w for w in words if w not in vocab]
        if missing:
            result[name] = dict(missing=missing)
            continue
        a, b, c, d = [vocab[w] for w in words]
        gap = (emb[a] - emb[c]) @ (emb[b] - emb[d])
        result[name] = dict(
            margin=float(gap), counts=counts[np.ix_([a, c], [b, d])].tolist()
        )
    return result


def seen_count(keys, held, size):
    triples = (
        held[:, :, 6].astype(np.int64) * size**2
        + held[:, :, 7].astype(np.int64) * size
        + held[:, :, 8]
    )
    pos = np.searchsorted(keys, triples).clip(max=len(keys) - 1)
    return (keys[pos] == triples).sum(1)


def measure(rows, vocab, held, masks):
    counts, edge, lag, keys = tally(rows, V)
    if "unseen" not in masks:
        masks["unseen"] = novel(keys, held, V) & masks["all"]
        masks["strict"] = masks["unseen"] & no_copy(held)
    counts_seen = seen_count(keys, held, V)
    local = dict(masks)
    for i in range(3):
        local[f"actual_seen_{i}"] = masks["all"] & (counts_seen == i)
    print(len(rows), "tallied", len(keys), flush=True)
    ops = operators(counts, edge, lag, keys)
    spaces, trace = bases(ops)
    adj = adjustment(keys, edge, held)
    result = dict(
        tokens=sum(map(len, rows)),
        unknown=int(sum(np.count_nonzero(s == 0) for s in rows)),
        search=trace,
        coverage=[int(local[f"actual_seen_{i}"].sum()) for i in range(3)],
    )
    hits = {}
    for name, space in spaces.items():
        emb = embedding(space)
        hits[name] = scores(emb, held, adj)
        result[name] = dict(
            geometry=residuals(space[0], ops), probes=probes(emb, counts, vocab)
        )
        for label, mask in local.items():
            result[name][label] = {
                k: float(v[mask].mean()) for k, v in hits[name].items()
            }
        print(name, result[name]["all"], result[name]["strict"], flush=True)
    return result, hits


def gains(history, held, masks):
    # Paired changes clustered by common last word. Same draws for all methods.
    out = {}
    for label, mask in masks.items():
        _, ids = np.unique(held[mask, 0, 7], return_inverse=True)
        totals = np.bincount(ids)
        draw = np.random.default_rng(105).integers(
            len(totals), size=(2000, len(totals))
        )
        denominator = totals[draw].sum(1)
        out[label] = {}
        for name, large in history[90000].items():
            small = history[5000][name]
            changes = dict(
                static_scale=large["static"] - small["static"],
                own_scale=large["own"] - small["own"],
                write=large["own"] - large["static"],
                vs_association=large["own"] - history[90000]["association"]["own"],
            )
            out[label][name] = {}
            for key, delta in changes.items():
                sums = np.bincount(ids, weights=delta[mask])
                sample = sums[draw].sum(1) / denominator
                out[label][name][key] = dict(
                    gain=float(delta[mask].mean()),
                    interval=np.quantile(sample, [0.025, 0.975]).tolist(),
                )
    return out


def main():
    vocab, data = load()
    main_pairs, same = sample(data[90000:])
    held = np.concatenate([main_pairs, same])
    masks = dict(all=np.arange(len(held)) < len(main_pairs))
    masks["same_no_copy"] = ~masks["all"]
    print("sampled", len(main_pairs), len(same), flush=True)
    results = {}
    history = {}
    for size in reversed(SIZES):
        results[size], history[size] = measure(data[:size], vocab, held, masks)
        print(
            "peak MiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            flush=True,
        )
    out = dict(
        gains=gains(history, held, masks),
        probes=PROBES,
        sizes=results,
        counts={k: int(v.sum()) for k, v in masks.items()},
    )
    Path("results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
