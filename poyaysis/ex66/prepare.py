"""Cache causal responses locally and form sufficient statistics by split."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

from candidates import HERE, corpus, np
from study import heads


def diverse(u):
    c = (u.T @ u) ** 2
    keep = []
    for i in range(len(c)):
        if all(c[i, j] < 0.90 for j in keep):
            keep.append(i)
    return keep


def features(stories, x, u):
    # Scores stay in [-1,1] since both factors are unit-vector projections.
    z = x @ u

    def story(s):
        q = z[s[:-1]]
        den = np.zeros_like(q)
        num = np.zeros_like(q)
        for lag in range(min(len(q), 16)):
            values = q[: len(q) - lag]
            weights = np.exp(q[lag:] * values)
            den[lag:] += weights
            num[lag:] += weights * values
        return (num / den).astype("f")

    count = sum(len(s) - 1 for s in stories)
    out = np.empty((count, len(u.T)), dtype="f")
    pos = 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        for start in range(0, len(stories), 64):
            for a in pool.map(story, stories[start : start + 64]):
                out[pos : pos + len(a)] = a
                pos += len(a)
    assert pos == count
    h = x[stories[0][:32]]
    np.testing.assert_allclose(out[:32], heads(h, u), atol=1e-7, rtol=0)
    return out


def chunks(stories, x, a, step=4096):
    inp = np.concatenate([s[:-1] for s in stories])
    t = np.concatenate([s[1:] for s in stories])
    for i in range(0, len(t), step):
        sl = slice(i, i + step)
        yield x[inp[sl]], a[sl].astype(float), t[sl]


def stats(stories, x, a):
    width = 65 + a.shape[1]
    gram = np.zeros((width, width))
    rhs = np.zeros((len(x), width))
    for h, y, t in chunks(stories, x, a):
        z = np.column_stack((np.ones(len(h)), h, y))
        gram += z.T @ z
        np.add.at(rhs, t, z)
    return gram, rhs.T


def prepare():
    start = time.monotonic()
    _, x, sets, rows, _, u = corpus()
    keep = diverse(u)
    u = u[:, keep]
    (HERE / "splits.json").write_text(json.dumps(rows) + "\n")
    print("diverse", len(keep), time.monotonic() - start, flush=True)
    store = {"keep": keep, "u": u}
    for name, stories in zip(("val", "fit"), (sets[1], sets[0])):
        now = time.monotonic()
        a = features(stories, x, u)
        print(name, a.shape, time.monotonic() - now, flush=True)
        if name == "fit":
            np.save(CACHE / "fit.npy", a)
        g, b = stats(stories, x, a)
        store[name + "_g"] = g
        store[name + "_b"] = b
        print("moments", name, time.monotonic() - start, flush=True)
        del a
    import resource

    store["seconds"] = time.monotonic() - start
    store["mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    np.savez(CACHE / "stats.npz", **store)


CACHE = HERE / "cache"
if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    prepare()
