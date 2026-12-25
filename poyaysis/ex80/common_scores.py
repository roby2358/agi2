"""Evaluate simulator and composed attention on fixed ex84 subsets."""

import ctypes as c
import json
from pathlib import Path
import numpy as np
import torch
from hard_positions import (
    balanced,
    behavior,
    energy,
    expand,
    final,
    fit,
    lookup,
    predict,
    states,
    stream,
    subsets,
)
from intertwine84 import (
    Daughter,
    attention,
    compile_attention,
    covariance,
    eigenvectors,
    lift,
    reduced_update,
)

ROOT = Path(__file__).resolve().parent


class Simulator:
    def __init__(self):
        self.batch = c.CDLL(str(ROOT / "build/bridge.so")).batch
        self.batch.argtypes = (
            [c.c_int] * 2 + [c.c_void_p] + [c.c_int] * 3 + [c.c_void_p] * 3
        )
        self.batch.restype = c.c_int

    def __call__(self, ids, mode, flags=0, rows=None):
        ids = ids.cpu().int().contiguous()
        b, n = ids.shape
        shape = (b, n, 128)
        if rows is None:
            x, a = (torch.empty(shape, dtype=torch.double) for _ in range(2))
        else:
            x, a = (v.contiguous() for v in rows)
            if any(
                v.shape != shape or v.dtype != torch.double or v.is_cuda for v in (x, a)
            ):
                raise ValueError("Expected CPU double state and update")
        p = torch.empty(b, n, 384, dtype=torch.double)
        if self.batch(
            b,
            n,
            ids.data_ptr(),
            mode,
            int(rows is not None),
            flags,
            x.data_ptr(),
            a.data_ptr(),
            p.data_ptr(),
        ):
            raise ValueError("Invalid simulator input")
        return x, a, p.exp_()


def geometry(a, target, u, mean, masks):
    full = energy(target - mean)
    kept = energy((target - mean) @ u)
    err = energy((a - target) @ u)
    out = {}
    for name, mask in masks.items():
        ratio = float(err[mask].sum() / kept[mask].sum())
        out[name] = dict(
            skill=1 - ratio,
            nrmse=ratio**0.5,
            capture=float(kept[mask].sum() / full[mask].sum()),
        )
    return out


class Review:
    def __init__(self, m, train):
        self.m = m
        self.sim = Simulator()
        self.table = fit(train, predict(m, train))
        x, _, a = states(m, train[:192])
        mu, cov = covariance(x)
        self.u = eigenvectors(cov)[:, :64]
        self.mean = a.mean((0, 1))
        self.compiled = compile_attention(m, self.u, lift(mu, cov, self.u))

    def score(self, x, a, p):
        result = behavior(p, self.ref, self.masks)
        for key, target in [("local", attention(self.m, x, 1)), ("original", self.a)]:
            metrics = geometry(a, target, self.u, self.mean, self.masks)
            for name, value in metrics.items():
                result[name][key] = value
        return result

    def evaluate(self, ids, compose):
        self.ids = ids
        x, _, self.a = states(self.m, ids)
        self.ref = final(self.m, ids, x, self.a)
        cut = final(self.m, ids, x, torch.zeros_like(self.a))
        two, _ = lookup(self.table, ids)
        masks = subsets(self.ref, two, cut)
        self.masks = {k: masks[k] for k in ("all", "miss", "both")}
        scores = dict(
            table=behavior(two, self.ref, self.masks),
            cut=behavior(cut, self.ref, self.masks),
        )
        arms = {}
        for mode, name in enumerate(("exact", "corrected", "combined", "discrete")):
            flags = 3 if mode == 3 else 0
            state, a, p = arms[name] = self.sim(ids, mode, flags)
            replay = self.sim(ids[:2], mode, flags, (state[:2], a[:2]))[2]
            torch.testing.assert_close(replay, p[:2], rtol=0, atol=1e-13)
            if mode == 0:
                for v, w in ((state, x), (a, self.a), (p, self.ref)):
                    torch.testing.assert_close(v, w, rtol=1e-9, atol=1e-10)
            scores[name] = self.score(state, a, p)
        a = expand(reduced_update(x @ self.u, self.compiled), self.u, self.mean)
        scores["state64"] = self.score(x, a, final(self.m, ids, x, a))
        if compose:
            compose(self, arms, scores)
        return dict(
            counts={k: int(v.sum()) for k, v in self.masks.items()}, scores=scores
        )


@torch.no_grad()
def run(path, compose=None):
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    source = ROOT / "build/fit.npz"
    train = (
        torch.tensor(np.load(source)["ids"]) if source.exists() else stream(m, 8000, 8)
    )
    review = Review(m, train)
    cache = ROOT.parent / "ex84/build/floor8900.npy"
    poems = torch.tensor(np.load(cache)) if cache.exists() else stream(m, 8900, 2)
    result = {}
    for name, ids in [("poems", poems), ("balanced", balanced(8902, 48))]:
        assert not set(map(tuple, train.tolist())) & set(map(tuple, ids.tolist()))
        result[name] = review.evaluate(ids, compose)
        print(name, result[name]["counts"], flush=True)
        for key, v in result[name]["scores"].items():
            print(key, *(round(v[k]["top"] * 100, 2) for k in review.masks), flush=True)
    Path(path).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(ROOT / "common.json")
