"""Can Whitman's word geometry bind a thing to its material?"""

from wordspace import build, counts, topics
from itertools import combinations, permutations
import json
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse.linalg import svds
from corpus import BUILD, encode
from lexical import tokenizer
from study import ROOT, unit

PAIRS = """ocean water beach sand field dirt mountain stone tree wood
window glass ring gold body flesh""".split()
SIZES = (2, 4, 6)


def space(a):
    c = a + a.T
    m = c.sum(0)
    ppmi = np.log(np.maximum(1, c * c.sum() / np.maximum(1, np.outer(m, m))))
    u, s, _ = svds(ppmi, k=64, random_state=98)
    return unit(u * np.sqrt(s))


def shape(d):
    z = unit(d)
    n = len(z)
    energy = np.linalg.svd(d, compute_uv=False) ** 2
    return [
        (np.sum(z.sum(0) ** 2) - n) / (n * (n - 1)),
        energy[:3].sum() / energy.sum(),
    ]


def compare(observed, null):
    return dict(
        observed=float(observed),
        shuffle_mean=float(np.mean(null)),
        shuffle_95=np.quantile(null, [0.025, 0.975]).tolist(),
        upper_tail=float((1 + np.sum(null >= observed)) / (1 + len(null))),
    )


def assignment(pred, y):
    delta = unit(pred)[..., 0, :] - unit(pred)[..., 1, :]
    gap = (delta * (y[..., 0, :] - y[..., 1, :])).sum(-1)
    return (gap > 1e-9) + 0.5 * (np.abs(gap) <= 1e-9)


def folds(n):
    rng = np.random.default_rng(98)
    for pair in combinations(range(n), 2):
        rest = np.delete(np.arange(n), list(pair))
        yield list(pair), np.array([rng.permutation(rest) for _ in range(16)])


def centered_ranks(scores):
    # A column bias cancels in a swap comparison but can change individual rankings.
    contrast = scores - scores.mean(axis=0)
    return 1 + (contrast > contrast.diagonal()[:, None]).sum(1)


def trio(x, y, pairs):
    """Compare independent choices with the six joint assignments."""
    two = []
    for i in range(3):
        train = [j for j in range(3) if j != i]
        two.append(x[i] @ np.linalg.pinv(x[train]) @ y[train])
    other = x[:3] @ np.linalg.pinv(x[3:]) @ y[3:]
    out = {}
    for name, pred in [
        ("direct", x[:3]),
        ("other5", other),
        ("rotate_two", np.array(two)),
    ]:
        scores = unit(pred) @ y.T
        row = dict(
            cosines=scores[:, :3].tolist(),
            ranks8=(1 + (scores > scores.diagonal()[:, None]).sum(1)).tolist(),
        )
        if name != "rotate_two":
            # Only compare permutations when all rows share one fixed map.
            row["assignments"] = {
                " ".join(pairs[2 * j + 1] for j in perm): float(
                    scores[range(3), perm].sum()
                )
                for perm in permutations(range(3))
            }
        out[name] = row
    return out


def retrieval(x, y, spans, freq, pairs):
    scores = x @ y.T
    ranks = 1 + (scores > scores.diagonal()[:, None]).sum(1)
    clean = []
    seen = []
    for held, _ in folds(len(x)):
        left, right = [set(t for i in held for t in spans[2 * i + j]) for j in (0, 1)]
        if left & right:
            continue
        win = assignment(x[held], y[held])
        clean.append(win)
        if all(freq[pairs[2 * i + j]] for i in held for j in (0, 1)):
            seen.append(win)
    return dict(
        first=int(sum(ranks == 1)),
        centered=centered_ranks(scores).tolist(),
        top3=int(sum(ranks <= 3)),
        choices={
            w: [pairs[2 * int(j) + 1], int(r)]
            for w, j, r in zip(pairs[::2], scores.argmax(1), ranks)
        },
        trio=trio(x, y, pairs),
        ranks_by_source={
            w: [pairs[2 * j + 1] for j in np.argsort(-row)]
            for w, row in zip(pairs[::2], scores)
        },
        disjoint=[float(sum(clean)), len(clean)],
        seen_disjoint=[float(sum(seen)), len(seen)],
    )


def evaluate(x, y, spans, freq, pairs):
    rng = np.random.default_rng(98)
    shuffled = np.array([y] + [rng.permutation(y) for _ in range(999)])
    metrics = np.array([shape(t - x) for t in shuffled])
    scores = []
    for held, orders in folds(len(x)):
        actual = shuffled[:, held]
        linear = x[held] @ np.linalg.pinv(x[orders[0]])
        full = linear @ shuffled[:, orders[0]]
        scores.append([assignment(x[held], actual), assignment(full, actual)])
    totals = np.array(scores).mean(axis=0)
    curve = {}
    for size in SIZES:
        results = []
        for held, orders in folds(len(x)):
            train = orders[:, :size]
            shift = (y[train] - x[train]).mean(1)
            translated = x[held] + shift[:, None, :]
            mapped = x[held] @ np.linalg.pinv(x[train]) @ y[train]
            results.append([assignment(p, y[held]) for p in (translated, mapped)])
        curve[size] = dict(
            zip(["translation", "linear"], np.mean(results, axis=(0, 2)).tolist())
        )
    stats = np.vstack([metrics.T, totals])
    return dict(
        retrieval=retrieval(x, y, spans, freq, pairs),
        curve=curve,
        **{
            name: compare(row[0], row[1:])
            for name, row in zip(["alignment", "energy", "direct", "linear6"], stats)
        },
    )


def discover(a, topic, labels_by_id):
    rows = np.argwhere(a >= 5)
    rows = rows[(rows.min(1) > 0) & (rows[:, 0] != rows[:, 1])]
    d = unit(topic[rows[:, 1]] - topic[rows[:, 0]])
    centers, labels = kmeans2(d, 24, iter=30, minit="++", seed=98)
    clusters = []

    def describe(i):
        return [labels_by_id[int(t)] for t in rows[i]]

    for k, c in enumerate(centers):
        ix = np.flatnonzero(labels == k)
        ix = ix[np.argsort(-(d[ix] @ c))]
        others = ix[~np.isin(rows[ix], rows[ix[0]]).any(1)]
        clusters.append(
            dict(
                size=len(ix),
                nearest=[describe(i) for i in ix[:5]],
                independent=len(others),
                examples=[describe(i) for i in others[:5]],
            )
        )
    return sorted(clusters, key=lambda c: -c["size"])


def neighborhood(vocab, topic):
    names = list(vocab)
    return {
        w: [
            names[i - 1]
            for i in np.argsort(-(topic @ topic[vocab[w]]))
            if i and i != vocab[w]
        ][:12]
        for w in PAIRS[::2]
    }


def proximity(seqs, vocab, a, b):
    distances = [
        abs(int(i) - int(j))
        for s in seqs
        for i in np.flatnonzero(s == vocab[a])
        for j in np.flatnonzero(s == vocab[b])
    ]
    return dict(
        nearest=min(distances, default=None),
        within8=sum(d <= 8 for d in distances),
        topic=sum(2 <= d <= 16 for d in distances),
    )


def main():
    freq, vocab, seqs, topic = build()
    adjacent = counts(seqs, 1)
    probes = PAIRS + ["soil"]
    out = dict(
        tokens=sum(map(len, seqs)),
        unknown=sum(int(np.sum(s == 0)) for s in seqs),
        vocabulary=len(vocab),
        probes={w: [freq[w], vocab[w]] for w in probes},
        proximity={
            a + " " + b: proximity(seqs, vocab, a, b)
            for a in PAIRS[:6:2]
            for b in ["water", "sand", "dirt", "soil"]
        },
        open_search=neighborhood(vocab, topic),
        clusters=discover(adjacent, topic, ["<unk>"] + list(vocab)),
    )
    tok = tokenizer()
    pieces = [[0]] + [encode(tok, w)[1:] for w in vocab]
    expanded = [np.array([t for i in s for t in pieces[i]]) for s in seqs]
    with np.load(BUILD / "loop.npz") as model:
        baseline = model["topics"].astype(float)
    out["bpe_ids"] = {w: pieces[vocab[w]] for w in probes}
    spaces = {
        "topics": topic,
        "near": space(adjacent),
        "wide": space(counts(seqs, 8)),
        "matched_bpe": topics(expanded),
        "bpe": baseline,
    }
    for material in ("dirt", "soil"):
        pairs = PAIRS.copy()
        pairs[5] = material
        out[material] = {}
        for name, emb in spaces.items():
            spans = [
                pieces[vocab[w]] if name.endswith("bpe") else [vocab[w]] for w in pairs
            ]
            v = unit(np.array([emb[s].sum(0) for s in spans]))
            result = evaluate(v[::2], v[1::2], spans, freq, pairs)
            out[material][name] = result
            print(
                material,
                name,
                result["direct"]["observed"],
                result["retrieval"]["trio"]["direct"]["cosines"],
                flush=True,
            )
    (ROOT / "geometry.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
