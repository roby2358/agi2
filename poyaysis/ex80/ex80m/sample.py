"""Pair the two output interventions on the same noise, with no input changes."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from daughter import Daughter, rms_norm

N, STEPS, SEED = 256, 96, 801301
CACHE = Path("build")


def noise():
    return np.random.default_rng(SEED).gumbel(size=(N, STEPS, 384))


def scores(model, ids, remove):
    # A vocabulary logit and the sum of matching pointer votes share
    # the same denominator. Rescale only the vocabulary part before sampling.
    cache = {}
    full = model.forward(ids, cache)[:, -1].exp()
    positions = cache["copy"][:, -1]
    copy = torch.zeros_like(full).scatter_add_(1, ids, positions)
    # Recover the normalized final state from the two original attention traces.
    x = model.embed[ids]
    w = model.W
    for layer in range(2):
        h = rms_norm(x)
        update = 0
        for head in range(2):
            name = f"layers.{layer}.heads.{head}"
            update = update + cache[name] @ (h @ w[name + ".v"].T) @ w[name + ".o"].T
        x = x + update + cache[f"layers.{layer}.mlp"] @ w[f"layers.{layer}.second"].T
    delta = rms_norm(x[:, -1]) @ remove
    altered = (full - copy) * (-delta).exp() + copy
    return torch.stack([full, altered], 1).log()


def distribution(logits):
    z = logits / 0.85
    z[..., 1] = -torch.inf
    return z.softmax(-1)


@torch.no_grad()
def generate():
    torch.set_num_threads(3)
    m = Daughter.load("../../ex76")
    remove = m.W["output.meaning"][:, 96:] @ m.W["descriptors"][96:]
    g = torch.from_numpy(noise())
    paths = torch.zeros(N, 2, STEPS + 1, dtype=torch.long)
    common = np.empty((N, STEPS, 2, 384), dtype="f")
    for start in range(0, N, 32):
        sl = slice(start, start + 32)
        for t in range(STEPS):
            ids = paths[sl, :, : t + 1].reshape(-1, t + 1)
            logits = scores(m, ids, remove)
            common[sl, t] = distribution(logits[::2]).numpy()
            paired = torch.stack([logits[::2, 0], logits[1::2, 1]], 1) / 0.85
            paired[:, :, 1] = -torch.inf
            paths[sl, :, t + 1] = (paired + g[sl, t, None]).argmax(-1)
        print("Pairs", start + 32, flush=True)
    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / "paths.npy", paths[:, :, 1:].numpy())
    np.save(CACHE / "common.npy", common)


def check(binary):
    draws = np.load(CACHE / "paths.npy")[:, 0, :64]
    raw = subprocess.check_output(
        [binary, "--mode", "exact", "--rollout"] + ["~"] * N,
        input=noise()[:, :64].tobytes(),
    )
    np.testing.assert_array_equal(draws, np.frombuffer(raw, dtype="<u2").reshape(N, 64))
    print("Matched C exact on", draws.size, "sampled characters")


if __name__ == "__main__":
    check(sys.argv[1]) if len(sys.argv) > 1 else generate()
