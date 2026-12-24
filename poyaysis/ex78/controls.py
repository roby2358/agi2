"""Follow-up controls after inspecting the 192-group cut."""

from run import (
    Daughter,
    Grouped,
    SEED,
    distances,
    tables,
    passages,
    measure,
    np,
    torch,
    json,
    Path,
    linkage,
    squareform,
    cut_tree,
    representatives,
)
from scipy.spatial.distance import pdist


def groups(rep, m):
    return [m.decode(np.flatnonzero(rep == r).tolist()) for r in np.unique(rep)]


def cosine(x):
    return squareform(pdist(x.T.numpy(), "cosine"))


def main():
    m = Daughter.load("../ex76")
    grouped = Grouped(m.W, {"config": m.c, "vocab": m.vocab})
    rng = np.random.default_rng(SEED + 1)
    ids = passages(m)
    ref = m.forward(ids).exp()
    ds = [distances(tables(m, i)) for i in range(2)]
    d = np.maximum(*ds)

    def cut(x, k):
        labels = cut_tree(linkage(squareform(x), method="complete"), n_clusters=k)[:, 0]
        return representatives(x, labels)

    def rate(rep):
        a = measure(grouped.evaluate(ids, rep), ref)
        a["replaced"] = (rep[ids.numpy()] != ids.numpy()).mean()
        return a

    out = {}
    for name, x in [
        ("descriptors", cosine(m.W["descriptors"])),
        ("embeddings", cosine(m.embed.T)),
        ("attention", d),
    ]:
        rep = cut(x, 192)
        out[name] = dict(results=rate(rep), groups=groups(rep, m))
        print(name, out[name]["results"], flush=True)
    for k in (192, 128, 12):
        rep = cut(d, k)
        other = np.flatnonzero(rep != np.arange(len(rep)))
        controls = []
        for _ in range(12):
            shuffled = rep.copy()
            shuffled[other] = rng.permutation(rep[other])
            controls.append(rate(shuffled))
        out[k] = dict(measured=rate(rep), controls=controls)
        print(k, out[k]["measured"], np.mean([r["tv"] for r in controls]), flush=True)
    Path("controls.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
