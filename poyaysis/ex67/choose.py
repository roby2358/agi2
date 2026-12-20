"""Freeze the best validation model and all prefix comparisons before testing."""

import json
import time
import resource
from spans import HERE, corpus, np
from ex67.build import CACHE
from select_heads import greedy, refit, WIDTHS


def moments(stories, x, arrays):
    src = np.concatenate([s[:-1] for s in stories])
    dst = np.concatenate([s[1:] for s in stories])
    width = 65 + sum(a.shape[1] for a in arrays)
    gram = np.zeros((width, width))
    rhs = np.zeros((len(x), width))
    assert all(len(a) == len(src) for a in arrays)
    for i in range(0, len(src), 4096):
        sl = slice(i, i + 4096)
        z = np.column_stack(
            [np.ones(len(src[sl])), x[src[sl]], *[a[sl] for a in arrays]]
        )
        gram += z.T @ z
        np.add.at(rhs, dst[sl], z)
    return gram, rhs.T


def choose():
    start = time.monotonic()
    _, x, (train, val, _), _ids = corpus()
    specs = json.loads((HERE / "pool.json").read_text())
    u = np.load(CACHE / "u.npy")
    full = []
    for name, stories in [("fit", train), ("val", val)]:
        arrays = [
            np.load(CACHE / f"{name}_{k}.npy", mmap_mode="r") for k in ("uni", "span")
        ]
        full.append(moments(stories, x, arrays))
        del arrays
        print(name, "moments", time.monotonic() - start, flush=True)
    np.savez(CACHE / "full.npz", g=full[0][0], b=full[0][1], v=full[1][0], h=full[1][1])
    orders = {}
    saved = {}
    for method, limit in (("uni", 65 + u.shape[1]), ("mixed", len(full[0][0]))):
        pair = [(a[:limit, :limit], b[:limit]) for a, b in full]
        order, gains = greedy(*pair, max(WIDTHS))
        curves = {}
        for width in WIDTHS:
            picks = order[:width]
            coefs, loss = refit(*pair, picks)
            saved[f"{method}_{width}"] = coefs
            counts = [
                1 if i < u.shape[1] else specs[i - u.shape[1]]["n"] for i in picks
            ]
            curves[str(width)] = {
                "loss": loss,
                "counts": np.bincount(counts, minlength=6)[1:].tolist(),
            }
            print(method, width, curves[str(width)], flush=True)
        orders[method] = {"order": order, "gains": gains, "validation": curves}
    winner = min(WIDTHS, key=lambda k: orders["mixed"]["validation"][str(k)]["loss"])
    np.savez(CACHE / "readouts.npz", **saved)
    picks = orders["mixed"]["order"][:winner]
    np.savez_compressed(
        HERE / "model.npz",
        w=saved[f"mixed_{winner}"],
        u=u[:, [i for i in picks if i < u.shape[1]]],
    )
    orders.update(
        unigrams=u.shape[1],
        chosen=winner,
        seconds=time.monotonic() - start,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    (HERE / "choices.json").write_text(json.dumps(orders, indent=2) + "\n")


if __name__ == "__main__":
    choose()
