"""Approximate interchangeability in the two first-layer attention score functions."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, "../ex76")
from daughter import Daughter, rms_norm

SEED = 78
COUNTS = [384, 360, 320, 256, 192, 128, 96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1]
GROUPS = {
    "seasons": "春夏秋冬",
    "pronouns": "我你妳他她",
    "numbers": "一二三四五六七八九十",
    "punctuation": "。！？，“”",
    "weather": "風雨雪霜雲",
    "time": "昨今明早晚夜",
    "flowers": "花梨桃荷",
    "family": "姊妹娘兒父母",
}
torch.set_num_threads(2)


def tables(model, index):
    prefix = f"layers.0.heads.{index}."
    h = rms_norm(model.embed)
    q, k = [(h @ model.W[prefix + s].T).numpy() for s in "qk"]
    left = np.pad(q[:, :64] @ k[:, :64].T, ((0, 0), (0, 1)))
    return left / np.sqrt(128), (q[:, 64:] @ k[:, 64:].T) / np.sqrt(128)


def extreme(left, right):
    # Each key slot can independently take its maximizing or minimizing character.
    return np.maximum(left.max(1) + right.max(1), -left.min(1) - right.min(1))


def distances(pair):
    left, right = pair
    query = np.stack([extreme(left - a, right - b) for a, b in zip(left, right)])
    earlier = squareform(pdist(left[:, :-1].T, "chebyshev"))
    current = squareform(pdist(right.T, "chebyshev"))
    return np.maximum.reduce([query, earlier, current])


def replacement_error(pair, rep):
    left, right = pair
    a = left - left[np.ix_(rep, np.r_[rep, len(rep)])]
    b = right - right[np.ix_(rep, rep)]
    return float(extreme(a, b).max())


def representatives(d, labels):
    rep = np.empty(len(labels), dtype=int)
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        rep[ids] = ids[d[np.ix_(ids, ids)].max(1).argmin()]
    return rep


class Grouped(Daughter):
    def _scores(self, x, name, index):
        if name.startswith("layers.0."):
            x = self.projected
        return super()._scores(x, name, index)

    def evaluate(self, ids, rep):
        self.projected = rms_norm(self.embed[torch.as_tensor(rep)[ids]])
        return self.forward(ids).exp()


def passages(m):
    ids = torch.zeros((48, 1), dtype=torch.long)
    rng = torch.Generator().manual_seed(SEED)
    for _ in range(63):
        logits = m.forward(ids)[:, -1]
        logits[:, 1] = -torch.inf
        nxt = torch.multinomial((logits / 0.85).softmax(1), 1, generator=rng)
        ids = torch.cat((ids, nxt), 1)
    return ids


def measure(actual, ref):
    tv = (actual - ref).abs().sum(-1) / 2
    same = actual.argmax(-1) == ref.argmax(-1)
    return dict(
        tv=tv.mean().item(),
        p95=torch.quantile(tv, 0.95).item(),
        agreement=same.double().mean().item(),
    )


def categories(m, d, rng):
    out = {}
    for name, chars in GROUPS.items():
        ids = [m.id[c] for c in chars if c in m.id]
        if len(ids) < 2:
            continue
        i, j = np.triu_indices(len(ids), 1)

        def means(a):
            return d[a[..., i], a[..., j]].mean(-1)

        observed = means(np.array(ids))
        null = means(
            np.array([rng.choice(len(d), len(ids), replace=False) for _ in range(4999)])
        )
        out[name] = dict(
            chars=m.decode(ids),
            mean=observed,
            null_mean=null.mean(),
            p=(1 + int((null <= observed).sum())) / 5000,
        )
    return out


def main():
    m = Daughter.load("../ex76")
    grouped = Grouped(m.W, {"config": m.c, "vocab": m.vocab})
    pairs = [tables(m, i) for i in range(2)]
    ds = [distances(pair) for pair in pairs]
    d = np.maximum(*ds)
    tree = linkage(squareform(d), method="complete")
    n = len(d)
    levels = np.r_[0, tree[:, 2]]
    gaps = [(levels[n - k + 1] / levels[n - k], k) for k in range(10, 351)]
    gap, k = max(gaps)
    rng = np.random.default_rng(SEED)
    result = dict(
        categories=categories(m, d, rng),
        largest_gap=dict(classes=k, ratio=gap),
        sweep=[],
    )
    curves = ["classes,joint,head0,head1"]
    cuts = [levels] + [
        np.r_[0, linkage(squareform(x), method="complete")[:, 2]] for x in ds
    ]
    for i in range(n):
        curves.append(",".join(map(str, [n - i] + [c[i] for c in cuts])))
    Path("curve.csv").write_text("\n".join(curves) + "\n")
    samples = passages(m)
    probes = torch.from_numpy(rng.permutation(np.tile(np.arange(n), 8)).reshape(48, 64))
    inputs = torch.cat([samples, probes])
    ref = m.forward(inputs).exp()
    print("unique generated characters", len(samples.unique()), flush=True)
    result["generated_types"] = len(samples.unique())
    memberships = {}
    for count in sorted(set(COUNTS + [k]), reverse=True):
        labels = cut_tree(tree, n_clusters=count)[:, 0]
        rep = representatives(d, labels)
        memberships[count] = {
            m.vocab[r]: m.decode(np.flatnonzero(rep == r).tolist())
            for r in np.unique(rep)
        }
        actual = grouped.evaluate(inputs, rep)
        if count == n:
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        null = []
        for _ in range(5):
            perm = rng.permutation(n)
            shuffled = perm[rep[np.argsort(perm)]]
            y = grouped.evaluate(inputs, shuffled)
            null.append(measure(y[:48], ref[:48]))
        row = dict(
            classes=count,
            epsilon=levels[n - count],
            joint_error=max(replacement_error(pair, rep) for pair in pairs),
            generated=measure(actual[:48], ref[:48]),
            balanced=measure(actual[48:], ref[48:]),
            random=null,
        )
        print(count, row["epsilon"], row["generated"], flush=True)
        result["sweep"].append(row)
    Path("results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    Path("groups.json").write_text(
        json.dumps(memberships, indent=1, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
