from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from soundings import (
    codec,
    train,
    held,
    segments,
    e,
    content,
    panel,
    bootstrap,
    OPENINGS,
    distribution,
)
from compile_stream import statistics, compile_embedding, basis, norm
from contexts import designs

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
GROUPS = """sailor farmer soldier captain
ship boat vessel steamer
mother father child son daughter
sea river ocean lake
hand arm foot head face
sun moon stars sky
red white blue green
hear see feel know
sing speak tell cry
morning evening night day""".splitlines()


def verb_contrast(x):
    """Post hoc check against other verbs instead of arbitrary content words."""
    left, right = ([codec.ids[w] for w in group.split()] for group in GROUPS[7:9])

    def within(g):
        gram = x[g] @ x[g].T
        return gram[~np.eye(len(g), dtype=bool)].mean()

    return float((within(left) + within(right)) / 2 - (x[left] @ x[right].T).mean())


def roles(emb, freq):
    x = emb[:, 80:104].astype(float)
    x /= np.maximum(1e-10, np.linalg.norm(x, axis=1, keepdims=True))
    pool = np.array(
        [
            i
            for i, w in enumerate(codec.labels)
            if content[i] and w.isalpha() and freq[i] > 0
        ]
    )
    scores = {}
    neighbors = {}
    for group in GROUPS:
        ids = [
            codec.ids[w] for w in group.split() if w in codec.ids and freq[codec.ids[w]]
        ]
        others = pool[~np.isin(pool, ids)]
        gaps = []
        for i in ids:
            sims = x @ x[i]
            ranked = pool[np.argsort(-sims[pool], kind="stable")]
            neighbors[codec.labels[i]] = [
                codec.labels[k] for k in ranked[ranked != i][:6]
            ]
            for j in ids:
                if i == j:
                    continue
                distance = np.abs(np.log(freq[others] / freq[j]))
                controls = others[np.argsort(distance, kind="stable")[:32]]
                gaps.append(sims[j] - sims[controls].mean())
        if gaps:
            scores[group] = float(np.mean(gaps))
    return dict(
        verb_contrast=verb_contrast(x),
        margin=float(np.mean(list(scores.values()))),
        groups=scores,
        neighbors=neighbors,
        empty=int((np.linalg.norm(x[pool], axis=1) == 0).sum()),
    )


def predict(h, m):
    return distribution(np.asarray(h)[None, :], m, True, True)[0][0, 0].astype(float)


def sample(m, text, seed):
    ids = [0] + codec.encode(text)
    rng = np.random.default_rng(seed)
    for _ in range(48):
        p = predict(ids, m)
        ids.append(
            int(np.argmax(np.log(np.maximum(1e-100, p)) + rng.gumbel(size=len(p))))
        )
    return codec.decode(ids)


def measure(models):
    rows = defaultdict(list)
    fresh = defaultdict(list)
    for k, h, t in panel(held):
        bits = -np.log2([predict(h, m)[t] for m in models.values()])
        rows[k].append(bits)
        if content[t] and t not in h:
            fresh[k].append(bits)

    def stats(groups):
        delta = {k: np.array(g)[:, 0:1] - np.array(g) for k, g in groups.items()}
        return dict(
            bits=np.concatenate(list(groups.values())).mean(0).tolist(),
            gain=bootstrap(delta),
        )

    return dict(order=list(models), all=stats(rows), fresh=stats(fresh))


def main():
    BUILD.mkdir(exist_ok=True)
    rows = [tuple(ids) for poem in train for ids in segments(codec, poem)]
    seqs = [np.asarray((0,) + row) for row in rows]
    size = len(codec.labels)
    freq = np.bincount(np.concatenate(rows), minlength=size)
    p, lift, _ = statistics(seqs, size)
    models = {"A": e.model}
    check = compile_embedding(seqs, p, lift, e.model["embed"])
    for k in check:
        np.testing.assert_allclose(check[k], e.model[k], atol=1e-6, rtol=1e-6)
    for name, mat, stats in designs(rows, size):
        embed = e.model["embed"].copy()
        embed[:, 80:104] = norm(basis(mat, 24))
        models[name] = compile_embedding(seqs, p, lift, embed)
        print(name, mat.shape, flush=True)
    result = dict(
        tokens=int(freq.sum()), slots=stats, roles={}, prediction=measure(models)
    )
    samples = {}
    for name, m in models.items():
        np.savez(BUILD / f"{name}.npz", **m)
        result["roles"][name] = roles(m["embed"], freq)
        samples[name] = [sample(m, s, 972100 + i) for i, s in enumerate(OPENINGS)]
    for key, data in [("results", result), ("samples", samples)]:
        (ROOT / f"{key}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item())
            + "\n"
        )
    print(result["prediction"]["fresh"])


if __name__ == "__main__":
    main()
