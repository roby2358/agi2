"""Recompile same-budget C projections and draw coupled sequences."""

import json
from pathlib import Path
import numpy as np
from core import (
    EMPTY,
    CACHE,
    assessment,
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


def candidates(frame, data, study):
    u, d = frame["u"], frame["discarded"]
    for key in ["discovery_gains", "write_energy"]:
        indices = np.argsort(-np.array(study[key]))
        for n in [2, 4, 8, 16]:
            yield key, n, np.column_stack((u[:, : 64 - n], d[:, indices[:n]]))
    state = frame["cov"]
    write = np.cov(data["clean"].reshape(-1, 128).T, bias=True)
    for weight in [0.1, 1, 10]:
        cov = state / np.trace(state) + weight * write / np.trace(write)
        yield "joint", weight, np.linalg.eigh(cov)[1][:, ::-1][:, :64]


def evaluate(basis, frame, tokens, noise):
    configure(basis, frame["mu"], frame["mw"])
    data = capture(tokens)
    ref = data["ref"]
    isolated = replay(data, data["rounded"], False)
    stats = dict(
        isolated=assessment(ref, isolated, noise),
        full=assessment(ref, data["full"], noise),
    )
    return stats, np.array([tv(ref, p).mean(1) for p in [isolated, data["full"]]])


def difference(delta):
    rng = np.random.default_rng(9906)
    means = delta[rng.integers(len(delta), size=(4000, len(delta)))].mean(1)
    return [float(delta.mean()), *np.quantile(means, [0.025, 0.975]).tolist()]


def main():
    a = json.loads(Path("ex99a/results.json").read_text())
    frame, discovery, selection = load("space"), load("base"), load("select")
    scores = {}
    selected = {}
    for name, setting, basis in candidates(frame, discovery, a):
        stats, _ = evaluate(basis, frame, selection["tokens"], selection["noise"])
        scores.setdefault(name, {})[setting] = stats
        if name not in selected or stats["isolated"]["tv"] < selected[name][0]:
            selected[name] = (stats["isolated"]["tv"], setting, basis)
    settings = {key: row[1] for key, row in selected.items()}
    print("frozen", settings, flush=True)
    bases = dict(
        state=frame["u"], **{name: value[2] for name, value in selected.items()}
    )
    noise, output, tokens = draw(9905, 64)
    earlier = np.vstack([discovery["tokens"], selection["tokens"]])
    assert not set(map(tuple, tokens)).intersection(map(tuple, earlier))
    final = {}
    arrays = dict(noise=noise, tokens=tokens, output=output)
    for name, basis in bases.items():
        stats, loss = evaluate(basis, frame, tokens, noise)
        if name == "state":
            reference = loss
        stats["paired_tv_delta"] = [difference(v) for v in loss - reference]
        for path, key in [(1, "full"), (2, "isolated")]:
            sampled = generate(noise, path, EMPTY)
            arrays[name + "_" + key] = sampled
            stats[key]["recursive"] = rollout(output, sampled)
            diff = (sampled != output).mean(1)
            stats[key]["delta_recursive"] = difference(
                diff - (arrays["state_" + key] != output).mean(1)
            )
        final[name] = stats
        arrays[name + "_basis"] = basis
        print(name, stats, flush=True)
    save("ex99c", dict(seed=9905, selection=scores, frozen=settings, final=final))
    np.savez(CACHE / "held.npz", **arrays)


if __name__ == "__main__":
    main()
