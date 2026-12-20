"""Prepare discovery and cache prefix features by split."""

import json
import time
from spans import HERE, corpus, discover, features, span_features, np

CACHE = HERE / "cache"


def build():
    start = time.monotonic()
    _tok, x, sets, ids = corpus()
    u, specs = discover(x, sets[0], ids["train"])
    print(len(specs), u.shape, time.monotonic() - start, flush=True)
    (HERE / "pool.json").write_text(json.dumps(specs) + "\n")
    (HERE / "splits.json").write_text(json.dumps(ids) + "\n")
    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / "u.npy", u)
    for name, stories in zip(("val", "fit"), (sets[1], sets[0])):
        for kind in ("span", "uni"):
            a = (
                span_features(stories, x, specs)
                if kind == "span"
                else features(stories, x, u)
            )
            np.save(CACHE / f"{name}_{kind}.npy", a)
            print(name, kind, a.shape, time.monotonic() - start, flush=True)
            del a


if __name__ == "__main__":
    build()
