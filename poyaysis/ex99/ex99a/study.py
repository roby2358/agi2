"""Which discarded write components change the next character?"""

import numpy as np
from scipy.stats import spearmanr
from core import (
    CACHE,
    EMPTY,
    assessment,
    first,
    sample,
    capture,
    configure,
    draw,
    generate,
    load,
    replay,
    rollout,
    save,
    tv,
)


def restore(data, axes):
    return data["rounded"] + (data["clean"] - data["rounded"]) @ axes @ axes.T


def score(data, axes):
    p = replay(data, restore(data, axes), False)
    return assessment(data["ref"], p, data["noise"])


def sweep(data, basis):
    base = score(data, EMPTY)
    gains = []
    for i in range(basis.shape[1]):
        corrected = score(data, basis[:, i : i + 1])
        gains.append(base["tv"] - corrected["tv"])
    return np.array(gains)


def once(data, axes, mask):
    # Intervene only at the first sampled disagreement in the unpatched hybrid.
    patch = restore(data, axes)
    writes = np.where(mask[:, :, None], patch, data["rounded"])
    prob = replay(data, writes, False)
    subset = assessment(data["ref"][mask], prob[mask], data["noise"][mask])
    generations = np.stack(
        [
            generate(g[None], int(t) + 3, axes)[0]
            for t, g in zip(np.where(mask.any(1), mask.argmax(1), 64), data["noise"])
        ]
    )
    expected = sample(prob, data["noise"])
    np.testing.assert_array_equal(expected[mask], generations[mask])
    return dict(
        subset,
        cases=int(mask.sum()),
        rescued=int((expected[mask] == data["output"][mask]).sum()),
        recursive=rollout(data["output"], generations),
    )


def group_results(data, basis, groups):
    out = {}
    mask = first(
        sample(replay(data, data["rounded"], False), data["noise"]) != data["output"]
    )
    for name, indices in groups.items():
        axes = basis[:, indices]
        generated = generate(data["noise"], 2, axes)
        out[name] = dict(
            score(data, axes),
            once=once(data, axes, mask),
            recursive=rollout(data["output"], generated),
        )
    return out


def main():
    frame = load("space")
    train = load("base")
    u, d = frame["u"], frame["discarded"]
    variance = np.diag(d.T @ frame["cov"] @ d)
    power = np.mean(((train["clean"] - frame["mw"]) @ d) ** 2, axis=(0, 1))
    gain = sweep(train, d)
    top = np.argsort(-gain)[:8]
    groups = dict(
        none=[],
        variance=list(range(8)),
        energy=np.argsort(-power)[:8].tolist(),
        effect=top.tolist(),
        all=list(range(64)),
    )
    print("discovery", groups["effect"], flush=True)
    noise, output, tokens = draw(9902, 32)
    data = dict(capture(tokens), noise=noise, output=output)
    np.savez(CACHE / "select.npz", **data)
    results = group_results(data, d, groups)
    rng = np.random.default_rng(9903)
    random = [
        score(data, d[:, rng.choice(64, 8, replace=False)])["tv"] for _ in range(12)
    ]
    # Replace the last eight axes of the original projection by PC65-72.
    # The remaining PC73-128 directions are identical in both studies.
    alt = np.column_stack((u[:, :56], d[:, :8]))
    configure(alt, frame["mu"], frame["mw"])
    altdata = dict(capture(tokens), noise=noise, output=output)
    shared = np.argsort(-gain[8:])[:8] + 8
    alt_results = group_results(
        altdata, d, dict(none=[], variance=list(range(8, 16)), effect=shared.tolist())
    )
    summary = dict(
        seed=9902,
        groups=groups,
        holdout=results,
        random=random,
        alternate=alt_results,
        alternate_effect=shared.tolist(),
        discovery_gains=gain.tolist(),
        variance=variance.tolist(),
        write_energy=power.tolist(),
        variance_rho=float(spearmanr(variance, gain).statistic),
        energy_rho=float(spearmanr(power, gain).statistic),
    )
    save("ex99a", summary)
    print(
        results,
        summary["variance_rho"],
        summary["energy_rho"],
        np.mean(random),
        alt_results,
    )


if __name__ == "__main__":
    main()
