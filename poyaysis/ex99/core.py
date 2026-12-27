"""Matched interventions on the C Daughter simulator. Run from ex99."""

import ctypes as ct
import json
import os
from pathlib import Path
import numpy as np

SIM = Path(os.environ["DAUGHTER_SIM"])
CACHE = Path("build")
D, V, N = 128, 384, 64
lib = ct.CDLL(str(CACHE / "bridge.so"))
lib.daughter_init()
for method in (lib.generate, lib.capture, lib.replay, lib.configure):
    method.restype = None


def pointers(*arrays):
    for a in arrays:
        if a is None:
            yield None
            continue
        assert a.flags.c_contiguous and a.dtype in (np.int32, np.float64)
        yield ct.c_void_p(a.ctypes.data)


def configure(basis, mu, mw):
    b = np.ascontiguousarray(basis.T)
    assert b.shape == (64, 128) and b.dtype == np.float64
    np.testing.assert_allclose(b @ b.T, np.eye(64), atol=1e-10)
    offset = mu - mu @ basis @ b
    restore = mw - mw @ basis @ b
    lib.configure(*pointers(b, offset, restore))


def generate(noise, path, axes):
    assert noise.shape[1:] == (N, V) and noise.dtype == np.float64
    output = np.empty(noise.shape[:2], np.int32)
    rows = np.ascontiguousarray(axes.T)
    assert rows.shape[1] == D and rows.dtype == np.float64
    for g, y in zip(noise, output):
        lib.generate(N, path, *pointers(g, y, rows), len(rows))
    return output


EMPTY = np.empty((D, 0))


def capture(tokens):
    assert tokens.dtype == np.int32 and tokens.shape[1] == N
    x, a, b, c = [np.empty((*tokens.shape, D)) for _ in range(4)]
    ref, full = [np.empty((*tokens.shape, V)) for _ in range(2)]
    for rows in zip(tokens, x, a, b, c, ref, full):
        lib.capture(N, *pointers(*rows))
    return dict(
        tokens=tokens,
        x=x,
        clean=a,
        floating=b,
        rounded=c,
        ref=np.exp(ref),
        full=np.exp(full),
    )


def replay(data, writes, local):
    out = np.empty_like(data["ref"])
    assert writes.shape == data["x"].shape and writes.dtype == np.float64
    for i, rows in enumerate(zip(data["tokens"], data["x"], writes, out)):
        lib.replay(N, *pointers(*rows, data["clean"][i] if local else None))
    return np.exp(out)


def draw(seed, n):
    noise = np.random.default_rng(seed).gumbel(size=(n, N, V))
    noise[:, :, 1] = -np.inf
    output = generate(noise, 0, EMPTY)
    sequences = np.zeros_like(output)
    sequences[:, 1:] = output[:, :-1]
    return noise, output, sequences


def split_error(data, u):
    residual = data["clean"] - data["floating"]
    retained = residual @ u @ u.T
    return dict(
        discarded=residual - retained,
        retained=retained,
        rounding=data["floating"] - data["rounded"],
    )


def tv(a, b):
    return np.abs(a - b).sum(-1) / 2


def sample(p, noise):
    return (np.log(p) / 0.85 + noise).argmax(-1)


def first(mask):
    return mask & (mask.cumsum(1) == 1)


def rollout(ref, other):
    diff = ref != other
    first_time = np.where(diff.any(1), diff.argmax(1) + 1, N + 1)
    return dict(
        different=int(diff.sum()),
        rate=float(diff.mean()),
        unchanged=int(sum(~diff.any(1))),
        mean_common=float((first_time - 1).mean()),
        median_first_censored=float(np.median(first_time)),
    )


def assessment(ref, other, noise):
    return dict(
        tv=float(tv(ref, other).mean()),
        agreement=float((ref.argmax(-1) == other.argmax(-1)).mean()),
        sampled=float((sample(ref, noise) == sample(other, noise)).mean()),
    )


def save(folder, summary):
    Path(folder, "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def load(name):
    with np.load(CACHE / (name + ".npz")) as f:
        return dict(f)


def calibration():
    # Keep the simulator's actual basis. Reconstruct discarded axes in its complement.
    tokens = np.loadtxt(SIM / "calibration.txt", dtype=np.int32, max_rows=192)
    model = json.loads((SIM / "projection.json").read_text())
    u = np.array(model["basis"]).T
    data = capture(tokens)
    x = data["x"].reshape(-1, D)
    mu = x.mean(0)
    mw = data["clean"].mean((0, 1))
    cov = np.cov(x.T, bias=True)
    complement = np.linalg.qr(u, mode="complete")[0][:, 64:]
    discarded = complement @ np.linalg.eigh(complement.T @ cov @ complement)[1][:, ::-1]
    np.testing.assert_allclose(mu - mu @ u @ u.T, model["offset"], atol=1e-10)
    np.testing.assert_allclose(mw - mw @ u @ u.T, model["restore"], atol=1e-10)
    return dict(u=u, mu=mu, mw=mw, cov=cov, discarded=discarded)
