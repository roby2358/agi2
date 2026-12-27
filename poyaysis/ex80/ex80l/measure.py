"""Replace Daughter's complete value paths while keeping its native forward pass."""

import copy
import json
from pathlib import Path

from ex80e.values import (
    Daughter,
    NAMES,
    PAIRS,
    CUE,
    contrast,
    first,
    maps,
    rms_norm,
    stimuli,
    torch,
)
from themes import READ
from prepare import draw

ROOT = Path(__file__).resolve().parent
KEYS = [f"layers.{i//2}.heads.{i%2}" for i in range(4)]
RANKS = (8, 16, 24, 32, 128)


def pooled(m, ids):
    states = [rms_norm(m.embed[ids]), rms_norm(first(m, ids))]
    result = []
    for i, name in enumerate(KEYS):
        h = states[i // 2]
        a = m._scores(h, name, i % 2).softmax(-1)
        result.append((a @ h).flatten(0, 1))
    return result


def factors(op, observations):
    # Best rank-k approximation to the observed writes, pulled back to input coordinates.
    right = torch.linalg.svd(observations @ op, full_matrices=False).Vh
    return op @ right.T, right


def tied(op, x, rank):
    # ex80f joint basis, using attention-pooled states rather than cue differences.
    y = x @ op
    gram = x.T @ x / x.square().sum() + y.T @ y / y.square().sum()
    u = torch.linalg.eigh(gram).eigenvectors[:, -rank:]
    b = torch.linalg.pinv(x @ u) @ (y @ u)
    return u @ b, u.T


def replace(m, bases, rank, indices):
    model = copy.copy(m)
    model.W = m.W.copy()
    for i in indices:
        left, right = bases[i]
        model.W[KEYS[i] + ".v"] = left[:, :rank].T
        model.W[KEYS[i] + ".o"] = right[:rank].T
    return model


def cue_scores(m):
    base = stimuli(m, 48)[:, 0].copy()
    scores = []
    for pair in PAIRS:
        base[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        ids = torch.tensor(base.reshape(-1, 22))
        scores.append(torch.as_tensor(contrast(m, m.forward(ids)[:, READ], pair)))
    return torch.stack(scores)


def predict(m, ids):
    z = torch.cat([m.forward(b)[:, 7:] for b in ids.split(24)])
    z[:, :, 1] = -torch.inf
    return z.softmax(-1)


def evaluate(m, ids, reference, cues):
    p = predict(m, ids)
    agree = p.argmax(-1) == reference.argmax(-1)
    boundary = torch.isin(ids[:, 7:], torch.tensor(m.encode("。，")))
    err = (cue_scores(m) - cues).abs().mean((0, 1))
    return dict(
        agreement=agree.double().mean().item(),
        boundary=agree[boundary].double().mean().item(),
        tv=(p - reference).abs().sum(-1).mean().item() / 2,
        cue_mae=err.tolist(),
    )


def sweep(m, ids, bases, x, ops):
    p, cues = predict(m, ids), cue_scores(m)
    results = {}
    for method, basis in bases.items():
        for rank in RANKS:
            name = f"{method}-{rank}"
            row = evaluate(replace(m, basis, rank, range(4)), ids, p, cues)
            results[name] = row
            print(name, row, flush=True)
    for rank in (24, 37):
        joint = [tied(a, h, rank) for h, a in zip(x, ops)]
        row = evaluate(replace(m, joint, rank, range(4)), ids, p, cues)
        results[f"joint-{rank}"] = row
        print("joint", rank, row)
    for i, name in enumerate(NAMES):
        results[name] = evaluate(replace(m, bases["pooled"], 24, [i]), ids, p, cues)
    return dict(
        scores=results,
        cue_reference=cues.mean((0, 1)).tolist(),
        boundaries=int(torch.isin(ids[:, 7:], torch.tensor(m.encode("。，"))).sum()),
    )


def calibration(m):
    states = pooled(m, draw(m, 801201, 64))
    return states, [factors(a, h) for a, h in zip(maps(m), states)]


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    x, fitted = calibration(m)
    ids = torch.cat([draw(m, 801202 + i, 48) for i in range(2)])
    ops = maps(m)
    bases = dict(
        raw=[factors(a, torch.eye(128, dtype=a.dtype)) for a in ops],
        pooled=fitted,
    )
    results = sweep(m, ids, bases, x, ops)
    from geometry import examine

    results["heads"] = examine(m, ops, bases, pooled(m, ids))
    (ROOT / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
