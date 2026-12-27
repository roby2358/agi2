"""Character relations at matched background positions, excluding position bias."""

from values import NAMES, first, rms_norm, stimuli, torch


def states(m):
    # All characters occupy the same slot, including markers.
    yield rms_norm(m.embed).unsqueeze(0)
    rows = []
    for background in stimuli(m, 64)[48:, 0, 0]:
        ids = torch.tensor(background[:10]).repeat(len(m.vocab), 1)
        ids[:, -1] = torch.arange(len(m.vocab))
        rows.append(rms_norm(first(m, ids)[:, -1]))
    yield torch.stack(rows)


def relations(m, h, i, op):
    name = f"layers.{i//2}.heads.{i%2}"
    q = h @ m.W[name + ".q"].T
    k = h @ m.W[name + ".k"].T
    prev, current = [
        (a @ b.mT).mean(0) / 128**0.5 for a, b in zip(q.chunk(2, -1), k.chunk(2, -1))
    ]
    lens = (h @ op).mean(0) @ m.unembed.T
    return dict(previous=prev, current=current, write=lens)


def neighborhoods(tables, alpha):
    # Compare two source characters by how all queries score them, then
    # compare those same characters by the vocabulary effects of their writes.
    near = {}
    for key, matrix in tables.items():
        features = (matrix if key == "write" else matrix.T)[alpha]
        unit = torch.nn.functional.normalize(features - features.mean(0), dim=1)
        sim = unit @ unit.T
        sim.fill_diagonal_(-torch.inf)
        near[key] = sim.topk(5).indices
    return {
        k: float(
            (near[k][:, :, None] == near["write"][:, None, :]).any(-1).double().mean()
        )
        for k in ("previous", "current")
    }


def neighbors(m, tables):
    alpha = torch.tensor([j for j, c in enumerate(m.vocab) if c.isalpha()])
    out, rankings = {}, {}
    for key, table in tables.items():
        z = table[alpha][:, alpha]
        z.fill_diagonal_(-torch.inf)
        rankings[key] = alpha[z.topk(5).indices]
    for c in "春琴娘手舟愛月雨":
        idx = int((alpha == m.id[c]).nonzero().item())
        out[c] = {k: m.decode(v[idx].tolist()) for k, v in rankings.items()}
    overlap = {
        k: float(
            (v[:, :, None] == rankings["write"][:, None, :]).any(-1).double().mean()
        )
        for k, v in rankings.items()
        if k != "write"
    }
    return dict(
        neighborhoods=neighborhoods(tables, alpha),
        examples=out,
        overlap=overlap,
        alphabet=len(alpha),
    )


def examine(m, ops, bases, held):
    inputs = list(states(m))
    out = {}
    for i, name in enumerate(NAMES):
        tables = relations(m, inputs[i // 2], i, ops[i])
        row = neighbors(m, tables)
        target = held[i] @ ops[i]
        for method, basis in bases.items():
            left, right = basis[i]
            approx = held[i] @ left[:, :24] @ right[:24]
            row[method] = float(
                (target - approx).square().sum() / target.square().sum()
            )
        out[name] = row
    return out
