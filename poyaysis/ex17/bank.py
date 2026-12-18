"""Compile aligned graphs once. Routing and decoding require only the installed bank."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex15"))
from align import search, fit, compile_maps


def world(names, verb):
    whole, boss, deputy, part = names
    return [
        (boss, verb, whole),
        (deputy, "administers", part),
        (part, "belongs to", whole),
    ]


kingdom = world(["kingdom", "king", "governor", "province"], "rules")
pack = world(["pack", "alpha", "beta", "group"], "leads")
fleet = world(["fleet", "admiral", "officer", "squadron"], "commands")


def discover(a, b):
    anchor = {a[0][2]: b[0][2]}
    matches = search(a, b, anchor)
    if len(matches) != 1:
        raise ValueError("ambiguous")
    x, y = [{i for e in graph for i in e[::2]} for graph in (a, b)]
    f, meta = fit(matches[0], x, y, anchor)
    return f, meta["source"], meta["target"]


class Bank:
    def __init__(self):
        self.entries = {}
        self.searches = 0
        self.enabled = True

    def install(self, key, f, src, dst):
        eye = np.eye(len(f))
        self.entries[key] = (
            compile_maps([f], [], eye, eye, width=2, addresses=1),
            src,
            dst,
        )

    def acquire(self, key, a, b):
        if not self.enabled:
            raise RuntimeError("search disabled")
        self.searches += 1
        self.install(key, *discover(a, b))

    def compose(self, k, a, b):
        m, x, y = self.entries[a]
        n, u, v = self.entries[b]
        if y != u:
            raise ValueError("incompatible intermediate basis")
        self.install(k, n.ov().sum(0) @ m.ov().sum(0), x, v)

    def query(self, k, name):
        m, x, y = self.entries[k]
        data = np.eye(len(m.w["payload"]))[x.index(name)][None, None]
        out = m.forward(data, np.array([[0]]), np.array([0]), hard=True)[0][0, : len(y)]
        if out.max() < 1e-6 or np.isclose(out, out.max()).sum() != 1:
            return None
        return y[int(out.argmax())]

    def save(self, path):
        import json

        arrays = {}
        manifest = {}
        for k, (m, x, y) in self.entries.items():
            manifest[k] = [m.info, x, y]
            arrays.update({k + "_" + n: w for n, w in m.w.items()})
        np.savez(path, manifest=json.dumps(manifest), **arrays)

    @classmethod
    def load(cls, path):
        import json
        from compiler import Frozen

        bank = cls()
        bank.enabled = False
        with np.load(path, allow_pickle=False) as data:
            for k, (info, x, y) in json.loads(str(data["manifest"])).items():
                weights = {
                    n: data[k + "_" + n]
                    for n in [
                        "Q",
                        "K",
                        "V",
                        "O",
                        "payload",
                        "keys",
                        "queries",
                        "readout",
                    ]
                }
                bank.entries[k] = Frozen(weights, info, []), x, y
        return bank
