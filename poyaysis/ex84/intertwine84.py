"""Can layer 1 attention descend to FFN0 family coordinates?"""

import json
from pathlib import Path
import numpy as np
import torch
from data import Daughter, draw
from slot_units import first, attention, rms_norm

D = 128
RANKS = (3, 6, 12, 21)
DRAWS = 8


def passages(m):
    source = Path("../ex80/build/fit.npz")
    if source.exists():
        fit = torch.tensor(np.load(source)["ids"][:192])
    else:
        fit = torch.cat([draw(m, seed, 96) for seed in (8000, 8001)])
    cache = Path("build/poems8400.npy")
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        np.save(cache, draw(m, 8400, 96).numpy())
    test = torch.tensor(np.load(cache))
    assert not set(map(tuple, fit.tolist())) & set(map(tuple, test.tolist()))
    return fit, test


def disjoint(m):
    rng = np.random.default_rng(8401)
    alphabet = rng.permutation([i for i, c in enumerate(m.vocab) if "一" <= c <= "鿿"])
    sets = []
    for pool, n in zip(np.array_split(alphabet, 2), (384, 192)):
        ids = np.stack([rng.choice(pool, 32, replace=False) for _ in range(n)])
        starts = np.cumsum(
            np.column_stack([np.zeros(n, int), rng.integers(6, 10, (n, 3))]), 1
        )
        ids[np.arange(n)[:, None], starts] = m.encode("~，。，")
        sets.append(torch.tensor(ids))
    return sets


def states(m, ids):
    base, acts = first(m, ids)
    write = acts @ m.W["layers.0.second"].T
    x = base + write
    return x, write, attention(m, x, 1)


def eigenvectors(cov):
    return torch.linalg.eigh(cov)[1].flip(1)


def family_basis(m):
    families = json.loads(Path("../ex83/results.json").read_text())["families"]
    w = m.W["layers.0.second"]
    columns = []
    for u in (33, 43, 85):
        ids = [u] + families[f"L0.{u}"]["near"]
        cols = w[:, ids]
        columns.append(torch.linalg.svd(cols / cols.norm(dim=0), full_matrices=False).U)
    # Interleave one principal direction per family at a time.
    basis = torch.stack(columns, dim=2).flatten(1)
    assert torch.linalg.matrix_rank(basis) == 21
    return torch.linalg.qr(basis).Q


def covariance(x):
    rows = x.flatten(0, 1)
    mu = rows.mean(0)
    return mu, (rows - mu).T @ (rows - mu) / len(rows)


def lift(mu, cov, u):
    # Least squares affine estimate of the state from its projected coordinates.
    b = torch.linalg.solve(u.T @ cov @ u, u.T @ cov)
    return torch.cat([b, (mu - mu @ u @ b)[None]])


def compile_attention(m, u, b):
    heads = []
    for i in range(2):
        key = f"layers.1.heads.{i}."
        q, k, v, o = (m.W[key + c] for c in "qkvo")
        query = b @ q.T
        keymap = b @ k.T
        halves = [
            query[:, s] @ keymap[:, s].T / D**0.5
            for s in (slice(0, 64), slice(64, None))
        ]
        heads.append((*halves, b @ v.T @ o.T @ u, m.W[f"position.{i}"]))
    return b @ b.T / D, heads


def reduced_update(y, compiled):
    """Runtime state is k coordinates plus a constant. No hidden 128-vector."""
    norm, heads = compiled
    t = y.shape[1]
    z = torch.cat([y, torch.ones_like(y[:, :, :1])], 2)
    h = z / ((z @ norm * z).sum(2, keepdim=True) + 1e-6).sqrt()
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    total = torch.zeros_like(y)
    for prior, current, write, pos in heads:
        score = h @ current @ h.transpose(1, 2)
        score[:, :, 1:] += h @ prior @ h[:, :-1].transpose(1, 2)
        a = (score + pos[:t, :t]).masked_fill(mask, -torch.inf).softmax(-1)
        total += a @ (h @ write)
    return total


def final(m, ids, x, update):
    state = x + update
    act = (rms_norm(state) @ m.W["layers.1.first"].T).relu()
    h = rms_norm(state + act @ m.W["layers.1.second"].T)
    n = h.shape[1]
    logits = h @ m.unembed.T + m.W["bias"][:n]
    both = torch.cat([logits, m._scores(h, "pointer", 2)], 2).softmax(2)
    return (
        both[:, :, :384]
        .clone()
        .scatter_add_(2, ids[:, None].expand(-1, n, -1), both[:, :, 384:])
    )


def energy(x):
    return x.square().sum()


def assess(m, u, stats, test, ids, ref):
    mu, cov, mean_update = stats
    x, write, update = test
    compiled = compile_attention(m, u, lift(mu, cov, u))
    predicted = reduced_update(x @ u, compiled)
    target = update @ u
    centered = update - mean_update
    variance = energy(centered @ u)
    error = energy(target - predicted)
    # Keep the compressed sequence fixed while exchanging discarded coordinates.
    delta = x.roll(1, 0) - x
    other = x + delta - (delta @ u) @ u.T
    clash = attention(m, other, 1) @ u - target
    # Causal removal restricted to the FFN0 residual write at every position.
    removed = (write @ u) @ u.T
    changed = x - removed
    after = attention(m, changed, 1)
    altered = final(m, ids, changed, after)
    return dict(
        skill=float(1 - error / variance),
        capture=float(variance / energy(centered)),
        rmse=float((error / target.numel()).sqrt()),
        fiber=float((energy(clash) / variance).sqrt()),
        invariant=float(((other - x) @ u).abs().max()),
        removed=float(energy(removed) / energy(write)),
        attention_change=float((energy(after - update) / energy(centered)).sqrt()),
        tv=float((altered - ref).abs().sum(2).mean() / 2),
        top=float((altered.argmax(2) != ref.argmax(2)).double().mean()),
    )


def projections(m, cov, write):
    bases = {
        "family": family_basis(m),
        "state": eigenvectors(cov),
        "write": eigenvectors(covariance(write)[1]),
    }
    rng = torch.Generator().manual_seed(8402)
    for i in range(DRAWS):
        bases[f"random{i}"] = torch.linalg.qr(
            torch.randn(D, 21, generator=rng, dtype=write.dtype)
        ).Q
    for name, basis in bases.items():
        ranks = RANKS if name != "state" else RANKS + (32, 64, 96, 128)
        yield name, {k: basis[:, :k] for k in ranks}


def study(m, fit_ids, test_ids):
    x, write, update = states(m, fit_ids)
    mu, cov = covariance(x)
    stats = mu, cov, update.mean((0, 1))
    test = states(m, test_ids)
    ref = final(m, test_ids, test[0], test[2])
    output = {}
    for name, spaces in projections(m, cov, write):
        output[name] = {
            k: assess(m, u, stats, test, test_ids, ref) for k, u in spaces.items()
        }
        print(
            name,
            [
                (k, round(s["skill"], 3), round(s["capture"], 3))
                for k, s in output[name].items()
            ],
            flush=True,
        )
    return output


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    results = {}
    for name, corpus in [("poems", passages), ("hanzi", disjoint)]:
        print(name, flush=True)
        results[name] = study(m, *corpus(m))
        Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
