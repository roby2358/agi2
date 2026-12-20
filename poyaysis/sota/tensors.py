"""Torch operations for ex60. All large tensors stay on the selected device."""

import numpy as np
import torch as t


def norm(h):
    z = h - h.mean(-1, keepdim=True)
    return z / (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()


def attend(x, u, ids):
    h = x[ids]
    z = h @ u
    window = t.nn.functional.pad(z, (0, 0, 15, 0)).unfold(1, 16, 1)
    logits = z.unsqueeze(-1) * window
    k = t.arange(16, device=x.device)
    valid = t.arange(z.shape[1], device=x.device)[:, None] + k >= 15
    weights = logits.masked_fill(~valid[None, :, None, :], -t.inf).softmax(-1)
    a = (weights * window).sum(-1)
    return a, norm(h + a @ u.T / 12)


def ff(h, param):
    w, b = param
    hidden = (h @ w + b).relu()
    return norm(h + hidden @ w.T / 128), hidden


def batches(stories, x, u, size, full=False):
    for j in range(0, len(stories), size):
        batch = stories[j : j + size]
        lengths = np.array(list(map(len, batch)))
        buf = np.zeros((len(batch), lengths.max()), dtype=np.int64)
        for i, s in enumerate(batch):
            buf[i, : len(s)] = s
        ids = t.as_tensor(buf, device=x.device)
        a, h = attend(x, u, ids)
        mask = t.arange(ids.shape[1], device=x.device) < t.as_tensor(
            lengths[:, None], device=x.device
        ) - (0 if full else 1)
        yield a[mask], h[mask], None if full else ids[:, 1:][mask[:, :-1]]


def windows(stories, h):
    rng = np.random.default_rng(590)
    offsets = []
    start = 0
    for s in stories:
        for a in np.array_split(np.arange(len(s)), 4):
            offsets.append(start + rng.integers(a[0], a[-1] - 14))
        start += len(s)
    return h[t.as_tensor(np.array(offsets)[:, None] + np.arange(16), device=h.device)]


def normalize_projectors(raw):
    # Match ex59's float32 pairwise reduction order for a 64x64 matrix.
    # Sum 128-element leaves in eight lanes, then combine adjacent leaves.
    parts = raw.square().view(len(raw), 32, 16, 8).unbind(2)
    z = parts[0]
    for part in parts[1:]:
        z = z + part
    for _ in range(3):
        z = z[..., ::2] + z[..., 1::2]
    z = z.squeeze(-1)
    while z.shape[1] > 1:
        z = z[:, ::2] + z[:, 1::2]
    return raw / z.sqrt()


def window_basis(w):
    if not w.is_cuda:
        _, s, vh = t.linalg.svd(w, full_matrices=False)
        return s, vh.mT

    # W = U S V^T, so W^T U / S gives V. The 16x16 Gram matrix
    # squares the condition number. Use direct SVD for small singular
    # values to preserve the absolute rank cutoff and basis accuracy.
    values, left = t.linalg.eigh(w @ w.mT)
    unsafe = values[:, 0] <= (values[:, -1] * 1e-12).clamp_min(1e-18)
    s = values.flip(-1).clamp_min(1e-18).sqrt()
    basis = (w.mT @ left.flip(-1)) / s[:, None, :]
    # One Newton-Schulz step removes first-order orthogonality error.
    basis = 1.5 * basis - 0.5 * (basis @ (basis.mT @ basis))
    indices = unsafe.nonzero().flatten()
    if indices.numel():
        _, exact, vh = t.linalg.svd(w[indices], full_matrices=False)
        s[indices] = exact
        basis[indices] = vh.mT
    return s, basis


def projectors(w):
    # Pad the null singular subspace with zeros and constrain ranks by the
    # actual span. Keep the ex59 cutoff in double precision for both passes.
    s, b = window_basis(w)
    b = b * (s > 1e-9)[:, None, :]
    z = w @ b
    ts = t.stack([z[:, d:].mT @ z[:, :-d] for d in (1, 2)], 1)
    gram = (ts @ ts.mT + ts.mT @ ts).cumsum(1)
    _, u = t.linalg.eigh(gram)
    u = u.flip(-1)
    energy = (u[:, :, None].mT @ ts[:, None] @ u[:, :, None]).square()
    energy[:, 0, 1] = 0
    energy = energy.sum(2)
    total = energy.sum((-2, -1), keepdim=False).unsqueeze(-1)
    kept = energy.cumsum(-1).cumsum(-2).diagonal(dim1=-2, dim2=-1)[..., :8] / total
    rev = energy.flip((-2, -1)).cumsum(-1).cumsum(-2)
    rest = rev.diagonal(dim1=-2, dim2=-1).flip(-1)[..., 1:9] / total
    r = t.arange(1, 9, device=w.device)
    valid = (
        (kept >= 0.05) & (rest >= 0.05) & (2 * r <= (s > 1e-9).sum(-1)[:, None, None])
    )
    err, idx = (1 - kept - rest).clamp_min(0).sqrt().masked_fill(~valid, t.inf).min(-1)
    mask = err.isfinite()
    rank = idx[mask] + 1
    bases = (b[:, None] @ u[..., :8])[mask] * (r <= rank[:, None])[:, None, :]
    f = normalize_projectors((bases @ bases.mT).flatten(1).float())
    c = (f @ f.T).clamp(0, 1)
    c.fill_diagonal_(1)
    return bases, c, mask.flatten().nonzero().flatten() // 2, rank


def complete(c):
    # Reciprocal nearest neighbours can merge together under complete
    # linkage. Recompute all neighbours after each parallel round.
    a = c.clone()
    a.fill_diagonal_(-1)
    idx = t.arange(len(a), device=a.device)
    labels = idx.clone()
    while True:
        score, j = a.max(1)
        i = idx[(j[j] == idx) & (idx < j) & ((1 - score) <= 0.1)]
        if not len(i):
            break
        k = j[i]
        a[i] = t.minimum(a[i], a[k])
        a[:, i] = t.minimum(a[:, i], a[:, k])
        a[k] = -1
        a[:, k] = -1
        targets = idx.clone()
        targets[k] = i
        labels = targets[labels]
    return labels


def choose(bases, c, windows, rank, hybrid):
    if hybrid:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        labels = fcluster(
            linkage(squareform(1 - c.cpu().numpy()), method="complete"),
            0.1,
            criterion="distance",
        )
        labels = t.as_tensor(labels - 1, device=c.device, dtype=t.long)
    else:
        labels = complete(c)
    n = len(c)
    ids = t.arange(n, device=c.device)
    strength = c.sum(1, dtype=t.float64) - 1
    maxima = t.full_like(strength, -t.inf).scatter_reduce_(0, labels, strength, "amax")
    reps = t.full_like(ids, n).scatter_reduce_(
        0, labels, t.where(strength == maxima[labels], ids, n), "amin"
    )

    def counts(keys):
        return t.bincount(t.unique(labels * n + keys) // n, minlength=n)

    support = counts(windows)
    stories = counts(windows // 4)
    key = (support * (n + 1) + stories) * (n + 1) - reps
    order = key.argsort(descending=True)
    reps = reps[order[reps[order] < n]]
    cols = bases[reps].transpose(1, 2)[t.arange(8, device=c.device) < rank[reps, None]]
    # Greedily accept the earliest surviving column, on the device.
    active = t.ones(len(cols), device=c.device, dtype=t.bool)
    chosen = []
    for _ in range(128):
        i = active.int().argmax()
        v = cols.index_select(0, i.view(1))[0]
        chosen.append(v)
        active &= (cols @ v).abs() < 0.99
    v = t.stack(chosen, 1)
    assert (v.T @ v - t.eye(128, device=c.device)).abs().max() < 0.99
    return v, {
        "candidates": n,
        "clusters": len(reps),
        "repeated": int((stories > 1).sum()),
        "rank_one": int((rank == 1).sum()),
    }


def compile_ff(v, h):
    b = t.quantile((h @ v).abs(), 0.75, dim=0)
    return t.cat((v, -v), 1), -b.repeat(2)


def features(a, h, params):
    yield "A", a
    yield "B", h
    for name, param in params.items():
        yield name, ff(h, param)[0]


def continuous(ids, x, u, size, full=False):
    """Keep 15 prior tokens for attention and emit each position once."""
    stop = len(ids) if full else len(ids) - 1
    for i in range(0, stop, size * 256):
        j = min(stop, i + size * 256)
        start = max(0, i - 15)
        seq = t.as_tensor(ids[start:j + 1], device=x.device)
        a, h = attend(x, u, seq[None, :j - start])
        offset = i - start
        yield a[0, offset:], h[0, offset:], None if full else seq[offset + 1:]


def fit(train, x, u, params, size, *, stream=False):
    gram = {}
    rhs = {}
    count = 0
    iterator = continuous if stream else batches
    for a, h, target in iterator(train, x, u, size):
        for name, y in features(a, h, params):
            if name not in gram:
                gram[name] = t.eye(y.shape[1], device=x.device, dtype=x.dtype)
                rhs[name] = x.new_zeros((len(x), y.shape[1]))
            gram[name] += y.T @ y
            rhs[name].index_add_(0, target, y)
        count += len(target)
    assert count == (len(train) - 1 if stream else 1039849)
    return {k: t.linalg.solve(g, rhs[k].T) for k, g in gram.items()}


def evaluate(test, x, u, params, read, size):
    hits = {k: t.zeros(2, dtype=t.long, device=x.device) for k in read}
    predictions = {k: [] for k in read}
    count = 0
    for a, h, target in batches(test, x, u, size):
        for name, y in features(a, h, params):
            scores = y @ read[name]
            best = scores.topk(5).indices
            predictions[name].append(best)
            ok = best == target[:, None]
            hits[name] += t.stack([ok[:, 0].sum(), ok.any(1).sum()])
        count += len(target)
    assert count == 20587
    return {k: v.tolist() for k, v in hits.items()}, {
        k: t.cat(v).cpu().numpy() for k, v in predictions.items()
    }
