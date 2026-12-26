"""Separate selection from the linear transformation of retrieved states."""

import json
from pathlib import Path
import numpy as np
from themes import CUE, READ, PAIRS, Daughter, rms_norm, torch, first, stimuli

ROOT = Path(__file__).resolve().parent
NAMES = ["L0H0", "L0H1", "L1H0", "L1H1"]
GROUPS = [g for pair in PAIRS for g in pair]


def maps(m):
    result = []
    for l in range(2):
        for i in range(2):
            name = f"layers.{l}.heads.{i}"
            result.append(m.W[name + ".v"].T @ m.W[name + ".o"].T)
    return result


def center(x):
    return x - x.mean(1, keepdim=True)


def sources(m, background, chars):
    ids = background[:, None, : CUE + 1].repeat(1, len(chars), 1)
    ids[:, :, CUE] = torch.tensor(chars)
    h = torch.cat([rms_norm(first(m, b))[:, -1] for b in ids.flatten(0, 1).split(128)])
    return [
        center(rms_norm(m.embed[ids[:, :, CUE]])),
        center(h.reshape(len(ids), len(chars), 128)),
    ]


def scalar(x, y):
    return (x * y).sum() / x.square().sum()


def skill(pred, actual):
    return float(1 - (pred - actual).square().sum() / actual.square().sum())


def geometry(x):
    u = torch.nn.functional.normalize(x, dim=-1)
    sim = (u @ u.transpose(1, 2)).mean(0).numpy()
    rng = np.random.default_rng(805)
    groups = np.array(
        [np.arange(48)] + [rng.permutation(48) for _ in range(1000)]
    ).reshape(-1, 12, 4)
    i, j = np.triu_indices(4, 1)
    avg = sim[groups[:, :, i], groups[:, :, j]].mean((1, 2))
    return dict(within=float(avg[0]), shuffle95=float(np.percentile(avg[1:], 95)))


def random_scores(x, y, z, w):
    rng = np.random.default_rng(850)
    scores = []
    for _ in range(32):
        U = torch.tensor(np.linalg.qr(rng.normal(size=(128, 24)))[0])
        B = torch.linalg.pinv(x @ U) @ (y @ U)
        scores.append(
            [skill(z @ U @ B, w @ U), float((w @ U).square().sum() / w.square().sum())]
        )
    return np.mean(scores, 0).tolist()


def investigate(m, operators):
    test = m.encode("".join(GROUPS))
    fit = [i for i, c in enumerate(m.vocab) if c.isalpha() and i not in test]
    base = torch.tensor(stimuli(m, 32)[:, 0, 0])
    train = sources(m, base[:16], fit)
    held = sources(m, base[16:], test)
    desc = (m.W["input.meaning"] @ m.W["descriptors"][:, fit]).T
    F = torch.linalg.svd(desc - desc.mean(0), full_matrices=False).Vh[:24].T
    result = dict(fit=len(fit), inputs=[geometry(x) for x in held], heads={})
    substitutions = []
    for i, A in enumerate(operators):
        x = train[i // 2].flatten(0, 1)
        z = held[i // 2]
        y = x @ A
        w = z @ A
        a = scalar(x, y)
        u, v = x @ F, y @ F
        actual = w @ F
        B = torch.linalg.pinv(u) @ v
        substitutions.append(
            {
                "scalar": a,
                "reduced": F @ B @ F.T,
                "outside": A - A @ F @ F.T,
                "oracle": A @ F @ F.T,
            }
        )
        perm = np.random.default_rng(805).permutation(len(fit))
        scrambled = torch.linalg.pinv(u) @ v.reshape(16, -1, 24)[:, perm].reshape(
            -1, 24
        )
        # Direct linear readout lens. Exclude the source itself from group scores.
        scores = (w.mean(0) @ m.unembed[test].T).numpy()
        np.fill_diagonal(scores, 0)
        grouped = scores.reshape(12, 4, 12, 4).sum((1, 3)) / (16 - 4 * np.eye(12))
        result["heads"][NAMES[i]] = dict(
            **geometry(w),
            scalar=float(a),
            scalar_skill=skill(a * z, w),
            capture=float(actual.square().sum() / w.square().sum()),
            projected=skill(z @ F @ B, actual),
            projected_scalar=skill(scalar(u, v) * (z @ F), actual),
            scrambled=skill(z @ F @ scrambled, actual),
            operator=skill(F @ B, A @ F),
            random=random_scores(x, y, z, w),
            lens=grouped.tolist(),
        )
    return result, substitutions


def midpoint(x):
    return x.reshape(-1, 2, 128).mean(1).repeat_interleave(2, 0)


def run(m, ids, ops, substitutions, edits, cache):
    x = m.embed[ids]
    for l in range(2):
        h = rms_norm(x)
        add = 0
        for head in range(2):
            i = 2 * l + head
            name = f"layers.{l}.heads.{head}"
            attention = cache[name]
            v = h @ ops[i]
            if i in edits:
                delta = h[:, CUE] - midpoint(h[:, CUE])
                original = delta @ ops[i]
                if edits[i] == "scalar":
                    substitute = substitutions[i]["scalar"] * delta
                elif edits[i] in ("reduced", "oracle", "outside"):
                    substitute = delta @ substitutions[i][edits[i]]
                elif edits[i] == "length":
                    substitute = torch.nn.functional.normalize(
                        delta, dim=1
                    ) * original.norm(dim=1, keepdim=True)
                elif edits[i] == "zero":
                    substitute = 0
                else:
                    raise ValueError(edits[i])
                v[:, CUE] += substitute - original
            add = add + attention @ v
        x = x + add
        x = (
            x
            + (rms_norm(x) @ m.W[f"layers.{l}.first"].T).relu()
            @ m.W[f"layers.{l}.second"].T
        )
    return rms_norm(x)[:, READ] @ m.unembed.T + m.W["bias"][READ]


def contrast(m, z, pair):
    a, b = [z[..., m.encode(s[1:])].logsumexp(-1) for s in pair]
    return ((a - b)[::2] - (a - b)[1::2]).reshape(-1, 2, 3).mean(-1).numpy()


def causal(m, ops, substitutions):
    variants = {"intact": {}}
    for kind in ["zero", "scalar", "length", "oracle", "reduced", "outside"]:
        for i, name in enumerate(NAMES):
            variants[name + "_" + kind] = {i: kind}
    for l in range(2):
        variants[f"L{l}_both"] = {2 * l: "zero", 2 * l + 1: "zero"}
    base = stimuli(m, 128)[:, 0].copy()
    results = {k: [] for k in variants}
    for pair in PAIRS:
        base[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        grouped = {k: [] for k in variants}
        for ids in torch.tensor(base.reshape(-1, 22)).split(64):
            cache = {}
            m.forward(ids, cache)
            for k, edit in variants.items():
                z = run(m, ids, ops, substitutions, edit, cache)
                grouped[k].append(contrast(m, z, pair))
        for k in variants:
            results[k].append(np.concatenate(grouped[k]))
    intact = np.stack(results["intact"])
    rng = np.random.default_rng(805)
    draws = rng.integers(128, size=(2000, 128))
    out = {}
    for k, rows in results.items():
        v = np.stack(rows)
        loss = intact - v
        means = loss.mean(0)[draws].mean(1)
        out[k] = dict(
            mean=v.mean((0, 1)).tolist(),
            loss=loss.mean((0, 1)).tolist(),
            ci=np.quantile(means, [0.025, 0.975], axis=0).tolist(),
            mae=np.abs(loss).mean((0, 1)).tolist(),
            by_pair=loss.mean(1).tolist(),
        )
    return out


if __name__ == "__main__":
    m = Daughter.load("../ex76")
    ops = maps(m)
    results, substitutions = investigate(m, ops)
    results["groups"] = GROUPS
    results["causal"] = causal(m, ops, substitutions)
    (ROOT / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    )
    for k, r in results["heads"].items():
        print(k, {a: round(b, 4) for a, b in r.items() if a not in ("lens", "random")})
    for k, r in results["causal"].items():
        print(k, np.round(r["mean"] + r["mae"], 4))
