"""Hold-out scoring, instrumentation, and interventions for ex13."""

import csv
import json
from itertools import combinations
from multiprocessing import get_context

import numpy as np
import torch as t

from geometry import basis, operators, residual, retrieve, unit
from train import CACHE, OUT, STEPS, model, prompts, world


def save(path, rows):
    with open(OUT / path, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def forward(net, x, change=None):
    h = net.tok_emb(x) + net.pos_emb(t.arange(4))
    pos = x[:, 3] - 68
    data = []
    for l, block in enumerate(net.blocks):
        z = block.ln1(h)
        att = block.attn
        q, k, v = att.qkv(z).view(len(x), 4, 3, 8, 9).unbind(2)
        alpha = t.einsum("bhd,bthd->bht", q[:, -1], k).div(3).softmax(-1)
        o = att.proj.weight.view(72, 8, 9)
        value = att.qkv.weight[144:].view(8, 9, 72)
        m = t.einsum("dhk,hki->hdi", o, value)
        writes = t.einsum("bht,bthk,dhk->bhd", alpha, v, o)
        out = att(z)
        assert t.allclose(
            writes.sum(1) + att.proj.bias, out[:, -1], atol=2e-5, rtol=2e-5
        )
        if change and l == change[0]:
            _, heads, mode = change
            delta = -writes[:, heads].sum(1)
            if mode == "route":
                delta += t.einsum(
                    "bht,bthk,dhk->bd",
                    alpha[:, heads].roll(1, 2),
                    v[:, :, heads],
                    o[:, heads],
                )
            if mode == "ov":
                # Orthogonal sign flips on input and output preserve singular values.
                signs = (
                    t.randint(2, (2, 72), generator=t.Generator().manual_seed(567))
                    * 2.0
                    - 1
                )
                delta += (
                    t.einsum("bht,bti,hdi->bd", alpha[:, heads], z * signs[0], m[heads])
                    * signs[1]
                )
                delta += t.einsum(
                    "hk,dhk->d", att.qkv.bias[144:].view(8, 9)[heads], o[:, heads]
                )
            if mode == "restore":
                delta += writes[:, heads].sum(1)
            out[:, -1] += delta
        h = h + out
        idx = t.arange(len(x))
        data.append(
            tuple(
                a.numpy().astype(float)
                for a in (z[idx, pos], h[:, -1], m, alpha, writes, alpha[idx, :, pos])
            )
        )
        h = h + block.ffn(block.ln2(h))
    return net.lm_head(net.ln_f(h[:, -1])), data


def avg(x):
    return x.reshape(-1, 32, *x.shape[1:]).mean(0)


def score(m, a, b):
    return np.mean([residual(m, u, v) for u, v in zip(a, b)], axis=0)


def ortho(x, y):
    u, _, v = np.linalg.svd(x.T @ y)
    return u @ v


def power(x):
    a = (abs(np.fft.rfft(x, axis=0)) ** 2).sum(-1)
    a[1:-1] *= 2
    return a / np.maximum(1e-12, a.sum(0))


def random_maps(rng, s):
    # Independent Haar left/right bases with the observed singular values.
    shape = (1000, *s.shape, 8)
    return (np.linalg.qr(rng.normal(size=shape))[0] * s[..., None, :]) @ np.linalg.qr(
        rng.normal(size=shape)
    )[0]


def probe(net, ids, graph, pair, splits, step, seed):
    rng = np.random.default_rng(seed + 1000)
    g = t.Generator().manual_seed(890)
    tr, va, _te = [np.argsort(ids[0])[r[: len(r) // 2]] for r in splits]

    def batch(domain, op):
        return prompts(t.tensor(ids[domain]).repeat(12), op, g)

    data = [forward(net, batch(d, r))[1] for d, r in [(0, 3), (1, 2), (0, 2), (1, 3)]]
    sample = [forward(net, batch(d, r))[1] for d, r in [(0, 3), (1, 2)]]
    records = []
    wide = []
    spectra = []
    groups = []
    nulls = []
    groupnull = []
    for l in range(4):
        src, _dst, mat, attention, writes, mass = data[0][l]
        x = avg(src)
        y = avg(data[1][l][1])
        spectrum = np.linalg.svd(mat, compute_uv=False)[:, :9]
        weights = spectrum / spectrum.sum(1, keepdims=True)
        rank = np.exp(-(weights * np.log(weights)).sum(1))
        for k in [31, 16, 8]:
            cx, u, ex = basis(x, k)
            cy, v, ey = basis(y, k)
            a = (x - cx) @ u
            b = (y - cy) @ v
            X = (avg(sample[0][l][0]) - cx) @ u
            Y = (avg(sample[1][l][1]) - cy) @ v
            left, px = operators(a, graph[0])
            right, py = operators(b, graph[1])
            m = v.T @ mat @ u
            err = score(m, left, right)
            val = (retrieve(X, Y, m)[:, va] == pair[va]).mean(1)
            wide.append(
                {
                    "update": step,
                    "layer": l,
                    "k": k,
                    "source_var": ex,
                    "target_var": ey,
                    "source_probe": px,
                    "target_probe": py,
                    "best_error": err.min(),
                    "best_val": val.max(),
                }
            )
        # Both self tests use independent identity outputs and a training-only fit.
        selves = []
        for d, (ix, iy) in enumerate([(0, 2), (3, 1)]):
            xx = avg(data[ix][l][0])
            yy = avg(data[iy][l][1])
            mx, p, _ = basis(xx, 8)
            my, q, _ = basis(yy, 8)
            aa = (xx - mx) @ p
            bb = (yy - my) @ q
            ll, _ = operators(aa, graph[d])
            rr, _ = operators(bb, graph[d])
            fit, check = (tr, va) if d == 0 else (pair[tr], pair[va])
            align = ortho(bb[fit], aa[fit]).T
            h = align @ q.T @ mat @ p
            scalar = np.trace(h, axis1=1, axis2=2) / 8
            distance = np.linalg.norm(
                h - scalar[:, None, None] * np.eye(8), axis=(1, 2)
            ) / np.linalg.norm(h, axis=(1, 2))
            selves.append(
                (
                    score(h, ll, ll),
                    distance,
                    score(align, rr, ll),
                    (retrieve(bb, aa, align)[check] == check).mean(),
                )
            )
        s = np.linalg.svd(m, compute_uv=False)
        candidates = random_maps(rng, s)
        null = score(candidates, left, right)
        valid = (retrieve(X[va], Y, candidates) == pair[va]).any(-1)
        nulls.append(np.where(valid, null, np.inf))
        shuffled = score(m, left, right[::-1])
        baseline = ortho(a[tr], b[pair[tr]]).T
        actual = avg(sample[0][l][4])
        centered = actual - actual.mean(0)
        ids2 = (unit(centered.transpose(1, 0, 2) @ v) @ unit(Y).T).argmax(-1)
        energy = np.linalg.norm(mat @ u, axis=(1, 2))
        action = np.linalg.norm(m, axis=(1, 2))
        profiles = unit(attention.transpose(1, 0, 2).reshape(8, -1))
        i, j = max(
            combinations(range(8), 2), key=lambda ij: profiles[ij[0]] @ profiles[ij[1]]
        )
        other = rng.choice(list(set(range(8)) - {i, j}), 2, replace=False).tolist()
        for label, heads in [
            ("similar", [i, j]),
            ("random", other),
            ("layer", list(range(8))),
        ]:
            combined = m[heads].sum(0)
            actual_pair = centered[:, heads].sum(1) @ v
            groups.append(
                {
                    "update": step,
                    "layer": l,
                    "kind": label,
                    "heads": "-".join(map(str, heads)),
                    "error": score(combined, left, right),
                    "val": (retrieve(X, Y, combined)[va] == pair[va]).mean(),
                    "write_val": (
                        (unit(actual_pair) @ unit(Y).T).argmax(1)[va] == pair[va]
                    ).mean(),
                }
            )
            if label == "similar":
                groupnull.append(score(candidates[:, heads].sum(1), left, right))
        for h in range(8):
            row = {
                "update": step,
                "layer": l,
                "head": h,
                "rank": rank[h],
                "source_mass": mass[:, h].mean(),
                "energy": np.linalg.norm(writes[:, h], axis=1).mean(),
                "retained": (action[h] / energy[h]) ** 2,
                "action": action[h],
                "error": err[h],
                "shuffle": shuffled[h],
                "val": val[h],
                "write_val": (ids2[h, va] == pair[va]).mean(),
                "anchor_val": (retrieve(X, Y, baseline)[va] == pair[va]).mean(),
                "probe_x": px,
                "probe_y": py,
            }
            for d, (se, dist, ae, av) in enumerate(selves):
                row.update(
                    {
                        f"self{d}": se[h],
                        f"distance{d}": dist[h],
                        f"align_error{d}": ae,
                        f"align_val{d}": av,
                    }
                )
            for r in range(2):
                row[f"left{r}"] = np.linalg.norm(m[h] @ left[r])
                row[f"right{r}"] = np.linalg.norm(right[r] @ m[h])
                row[f"err{r}"] = residual(m[h], left[r], right[r])
            row["singular"] = " ".join(f"{z:.6g}" for z in spectrum[h])
            records.append(row)
        perm = rng.permutation(32)
        for name, z in (
            [("source", x), ("target", y[pair]), ("layer", actual.sum(1))]
            + [(str(h), actual[:, h]) for h in range(8)]
            + [("omit" + str(h), actual.sum(1) - actual[:, h]) for h in range(8)]
        ):
            spectra.append(
                {
                    "update": step,
                    "layer": l,
                    "item": name,
                    "energy": " ".join(f"{z:.6g}" for z in power(z)),
                    "shuffled": " ".join(f"{z:.6g}" for z in power(z[perm])),
                }
            )
    threshold = np.quantile(np.column_stack(nulls).min(1), 0.05)
    for row in records:
        row["cutoff"] = threshold
    for row in groups:
        row["pair_cutoff"] = np.quantile(np.min(groupnull, axis=0), 0.05)
    return records, wide, spectra, groups


def interventions(net, ids, pair, splits, table, heads, groups, step, seed):
    rng = t.Generator().manual_seed(459)
    valid = [r for r in heads if r["val"] > 1 / 32 and r["action"] > 1e-6]
    top = min(valid or heads, key=lambda r: r["error"])
    l, h = top["layer"], top["head"]
    control = min(
        [r for r in heads if r["layer"] == l and r["head"] != h],
        key=lambda r: abs(r["energy"] - top["energy"]),
    )
    best = min((r for r in groups if r["kind"] == "similar"), key=lambda r: r["error"])
    gl = best["layer"]
    gh = [int(x) for x in best["heads"].split("-")]
    other = next(r for r in groups if r["kind"] == "random" and r["layer"] == gl)
    actions = {
        "base": None,
        "remove": (l, [h], "zero"),
        "energy": (l, [control["head"]], "zero"),
        "restore": (l, [h], "restore"),
        "route": (l, [h], "route"),
        "ov": (l, [h], "ov"),
        "pair": (gl, gh, "zero"),
        "random_pair": (gl, list(map(int, other["heads"].split("-"))), "zero"),
        "first": (gl, gh[:1], "zero"),
        "second": (gl, gh[1:], "zero"),
        "layer": (gl, list(range(8)), "zero"),
    }
    rows = []
    example = {}
    # Fresh prompts test both directions and within-domain controls.
    for task, op, clean in [
        ("clean", 3, True),
        ("distractor", 3, False),
        ("step", 0, False),
        ("reflect", 1, False),
        ("identity", 2, False),
    ]:
        src = t.tensor(splits[2]).repeat(16)
        y = table[src, op]
        x = prompts(src, op, rng, clean)
        if not clean:
            col = 1 - (x[:, 3] - 68)
            j = t.arange(len(src))
            x[j, col] = t.where(x[j, col] == y, (y + 1) % 64, x[j, col])
        for name, change in actions.items():
            logits, trace = forward(net, x, change)
            if name == "base":
                original = logits
                if task == "distractor":
                    example = {
                        "tokens": x[0].tolist(),
                        "target": int(y[0]),
                        "pred": int(logits[0].argmax()),
                        "selected": [l, h],
                        "weights": trace[l][3][0, h].tolist(),
                        "write": trace[l][4][0, h].tolist(),
                    }
            if name == "restore":
                assert t.equal(logits, original)
            pred = logits.argmax(1)
            rows.append(
                {
                    "update": step,
                    "task": task,
                    "action": name,
                    "layer": l,
                    "head": h,
                    "eligible": int(bool(valid)),
                    "accuracy": float((pred == y).float().mean()),
                    "logp": float(logits.log_softmax(1)[t.arange(len(src)), y].mean()),
                    "anchor_fraction": float(
                        t.isin(pred, t.tensor(splits[0])).float().mean()
                    ),
                    "changed": float((pred != original.argmax(1)).float().mean()),
                }
            )
    return rows, example


@t.no_grad()
def run(key):
    seed = int(key[1])
    ids, graph, pair, splits, table = world(seed, key[0])
    net = model()
    meta = json.loads((OUT / f"{key}.json").read_text())
    assert len(meta["history"]) == 6
    for r, step in zip(meta["history"], STEPS):
        r["update"] = step
    best = max(meta["history"], key=lambda r: (r["val"], -r["loss"]))["update"]
    meta["selected"] = best
    meta["violations"] = float((pair[graph[0]] != graph[1][:, pair]).mean())
    (OUT / f"{key}.json").write_text(json.dumps(meta, indent=2) + "\n")
    tables = [[] for _ in range(5)]
    for step in STEPS:
        net.load_state_dict(t.load(CACHE / f"{key}-{step}.pt", weights_only=True))
        outputs = probe(net, ids, graph, pair, splits, step, seed)
        for a, b in zip(tables[:4], outputs):
            a.extend(b)
        if step in (best, 10000):
            rows, example = interventions(
                net, ids, pair, splits, table, outputs[0], outputs[3], step, seed
            )
            tables[4].extend(rows)
            # Test retrieval after selection, using fresh independent templates.
            gen = t.Generator().manual_seed(913)
            x, y = [
                forward(net, prompts(t.tensor(ids[d]).repeat(24), r, gen))[1]
                for d, r in [(0, 3), (1, 2)]
            ]
            calibration = t.Generator().manual_seed(890)
            xc, yc = [
                forward(net, prompts(t.tensor(ids[d]).repeat(12), r, calibration))[1]
                for d, r in [(0, 3), (1, 2)]
            ]
            test = ids[0].argsort()[splits[2][:8]]
            for l in range(4):
                a = avg(x[l][0])
                b = avg(y[l][1])
                ma, u, _ = basis(avg(xc[l][0]), 8)
                mb, v, _ = basis(avg(yc[l][1]), 8)
                pred = retrieve((a - ma) @ u, (b - mb) @ v, v.T @ x[l][2] @ u)
                for h, row in enumerate(outputs[0][l * 8 : l * 8 + 8]):
                    row["test"] = float((pred[h, test] == pair[test]).mean())
            if key == "A0" and step == 10000:
                (OUT / "trace.json").write_text(json.dumps(example, indent=2) + "\n")
    for r in tables[0]:
        r.setdefault("test", "")
    for name, records in zip(["heads", "widths", "modes", "groups", "effects"], tables):
        for row in records:
            for k, val in row.items():
                if isinstance(val, (float, np.floating)):
                    row[k] = round(float(val), 7)
        save(f"{key}-{name}.csv", records)
    print(key, best, flush=True)


if __name__ == "__main__":
    jobs = [k + str(s) for s in range(5) for k in "ABCDE"]
    with get_context("fork").Pool(6) as pool:
        pending = []
        for key in jobs:
            assert (CACHE / f"{key}-10000.pt").exists()
            pending.append(pool.apply_async(run, (key,)))
        for result in pending:
            result.get()
