"""Fit low-rank head writes and intervene on paired cue differences."""

from pathlib import Path
import json
from values import (
    torch,
    np,
    Daughter,
    GROUPS,
    NAMES,
    PAIRS,
    CUE,
    stimuli,
    sources,
    maps,
    skill,
    run,
    contrast,
)


def top(c, k):
    return torch.linalg.eigh(c).eigenvectors[:, -k:]


def fit_maps(x, y, f, perm):
    k = f.shape[1]

    def tied(u):
        return u @ torch.linalg.pinv(x @ u) @ (y @ u) @ u.T

    c = x.T @ x / x.square().sum() + y.T @ y / y.square().sum()
    r = top(y.T @ y, k)
    inv = torch.linalg.pinv(x)
    q, b = torch.linalg.qr(inv @ (y @ r))
    return (
        dict(
            descriptor=tied(f),
            shared=tied(top(c, k)),
            budget=tied(top(c, 40)),
            fixed=f @ torch.linalg.pinv(x @ f) @ y,
            separate=q @ b @ r.T,
            shuffled=inv @ (y[perm] @ r) @ r.T,
        ),
        q,
        b,
        r,
    )


def evaluate(m, ops, models):
    base = stimuli(m, 160)[32:, 0].copy()
    results = {}
    for pair in PAIRS:
        base[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        grouped = {}
        for ids in torch.tensor(base.reshape(-1, 22)).split(64):
            cache = {}
            m.forward(ids, cache)

            def measure(key, edit, subs=None):
                grouped.setdefault(key, []).append(
                    contrast(m, run(m, ids, ops, subs, edit, cache), pair)
                )

            measure("intact", {})
            for i, name in enumerate(NAMES):
                measure(name + "_zero", {i: "zero"})
                for arm, M in models[i].items():
                    measure(name + "_" + arm, {i: "reduced"}, {i: {"reduced": M}})
        for key, rows in grouped.items():
            results.setdefault(key, []).append(np.concatenate(rows))
    ref = np.stack(results["intact"])
    draws = np.random.default_rng(806).integers(128, size=(2000, 128))
    out = {}
    for key, v in results.items():
        err = np.abs(v - ref)
        out[key] = dict(
            mean=np.mean(v, (0, 1)).tolist(),
            mae=err.mean((0, 1)).tolist(),
            pair_mae=err.mean(1).tolist(),
        )
        if key.endswith("_separate"):
            for control in ["shared", "budget"]:
                gain = np.abs(results[key.replace("separate", control)] - ref) - err
                out[key][control + "_gain_ci"] = np.quantile(
                    gain.mean(0)[draws].mean(1), [0.025, 0.975], axis=0
                ).tolist()
        print(key, np.round(out[key]["mean"] + out[key]["mae"], 5))
    return out


def main():
    m = Daughter.load("../ex76")
    ops = maps(m)
    test = m.encode("".join(GROUPS))
    fit = [i for i, c in enumerate(m.vocab) if c.isalpha() and i not in test]
    base = torch.tensor(stimuli(m, 32)[:, 0, 0])
    train = sources(m, base[:16], fit)
    held = sources(m, base[16:], test)
    desc = (m.W["input.meaning"] @ m.W["descriptors"][:, fit]).T
    f = top((desc - desc.mean(0)).T @ (desc - desc.mean(0)), 24)
    perm = (
        np.arange(16 * len(fit))
        .reshape(16, -1)[:, np.random.default_rng(806).permutation(len(fit))]
        .flatten()
    )
    out = dict(fit=len(fit), pairs=PAIRS, heads={})
    models = []
    for i, A in enumerate(ops):
        x = train[i // 2].flatten(0, 1)
        z = held[i // 2].flatten(0, 1)
        arms, q, b, r = fit_maps(x, x @ A, f, perm)
        models.append(arms)
        out["heads"][NAMES[i]] = dict(
            overlap=float((q.T @ r).square().sum() / 24),
            operator_error=float(((A @ r - q @ b).norm() / (A @ r).norm())),
            error={k: 1 - skill(z @ M, z @ A) for k, M in arms.items()},
        )
    out["effects"] = evaluate(m, ops, models)
    Path(__file__).with_name("results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
