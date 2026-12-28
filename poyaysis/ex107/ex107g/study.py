"""Projection and residual energy in a span of previous content words."""

import numpy as np


def gram(vectors):
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return unit @ unit.T


def projection(kernel, calls, answers, content):
    energy, novel = np.zeros((2, *answers.shape[:2]))
    for i, (call, candidates) in enumerate(zip(calls, answers, strict=True)):
        basis = np.unique(call[content[call]])
        if not len(basis):
            continue
        inverse = np.linalg.pinv(
            kernel[np.ix_(basis, basis)], rcond=1e-9, hermitian=True
        )
        cross = kernel[candidates[..., None], basis]
        captured = ((cross @ inverse) * cross).sum(-1).clip(0, 1)
        valid = content[candidates]
        unseen = valid & ~np.isin(candidates, basis)
        for values, mask in ((energy, valid), (novel, unseen)):
            values[i] = (captured * mask).sum(1) / mask.sum(1).clip(1)
    return energy.round(12), novel.round(12)


def score(bank):
    content = bank["content"]
    kernel = gram(bank["E"] @ bank["T"][3])
    n = bank["x"].shape[1]
    sample = bank["train"][:4000]
    reference, _ = projection(kernel, sample[:, :n], sample[:, None, n:], content)
    energy, novel = projection(kernel, bank["x"], bank["y"], content)
    # Midranks give equal credit at tied reference values.
    residual = np.sort(1 - reference.ravel())
    left = np.searchsorted(residual, 1 - energy, side="left")
    right = np.searchsorted(residual, 1 - energy, side="right")
    central = 1 - np.abs((left + right) / len(residual) - 1)
    raw, _ = projection(gram(bank["E"]), bank["x"], bank["y"], content)
    return {"central": central, "projected": energy, "novel": novel, "raw": raw}
