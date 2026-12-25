"""Follow-up to the ex80 review. Test conditional commutation and downstream choices."""

import json
from pathlib import Path

import numpy as np
from floor import fit, lookup, predict, balanced
from intertwine84 import (
    Daughter,
    compile_attention,
    covariance,
    draw,
    final,
    lift,
    projections,
    reduced_update,
    states,
    torch,
)


def stream(m, seed, batches):
    cache = Path(f"build/floor{seed}.npy")
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        rows = torch.cat([draw(m, seed + i, 96) for i in range(batches)])
        np.save(cache, rows.numpy())
    return torch.tensor(np.load(cache))


def subsets(ref, table, cut):
    answer = ref.argmax(-1)
    miss = answer != table.argmax(-1)
    head = answer != cut.argmax(-1)
    return {
        "all": torch.ones_like(miss),
        "hit": ~miss,
        "miss": miss,
        "head": head,
        "both": miss & head,
    }


def behavior(p, ref, masks):
    hit = (p.argmax(-1) == ref.argmax(-1)).double()
    tv = (p - ref).abs().sum(-1) / 2
    return {
        k: dict(top=float(hit[v].mean()), tv=float(tv[v].mean()))
        for k, v in masks.items()
    }


def paired(p, cut, ref, mask):
    # Keep all positions of each sampled sequence together.
    answer = ref.argmax(-1)
    wins = (p.argmax(-1) == answer).int() - (cut.argmax(-1) == answer).int()
    change = (wins * mask).sum(1).numpy()
    size = mask.sum(1).numpy()
    rows = np.random.default_rng(8404).integers(len(size), size=(2000, len(size)))
    samples = change[rows].sum(1) / size[rows].sum(1)
    return [
        float(change.sum() / size.sum()),
        *np.quantile(samples, [0.025, 0.975]).tolist(),
    ]


def expand(projected, u, mean):
    # Restore only the fit mean in coordinates outside U.
    return mean + (projected - mean @ u) @ u.T


def energy(x):
    return x.square().sum(-1)


def position_only(compiled):
    norm, heads = compiled
    return norm, [
        (torch.zeros_like(prior), torch.zeros_like(current), write, pos)
        for prior, current, write, pos in heads
    ]


def examples(m, ids, ref, two, cut, pos, p, mask):
    items = []
    for hit in (True, False):
        selected = mask & ((p.argmax(-1) == ref.argmax(-1)) == hit)
        for r, t in selected.nonzero().tolist():
            prefix = m.decode(ids[r, : t + 1].tolist())
            if t < 12 or "\n" in prefix:
                continue
            items.append(
                dict(
                    row=r,
                    t=t,
                    prefix=prefix,
                    **{
                        k: m.vocab[int(v[r, t].argmax())]
                        for k, v in [
                            ("exact", ref),
                            ("table", two),
                            ("cut", cut),
                            ("position", pos),
                            ("reduced", p),
                        ]
                    },
                )
            )
            break
    return items


def assess(m, ids, fit_stats, test, u, masks, ref, cut, two):
    mu, cov, mean = fit_stats
    x, _, a = test
    actual = a @ u
    compiled = compile_attention(m, u, lift(mu, cov, u))
    pred = reduced_update(x @ u, compiled)
    variance = energy((a - mean) @ u)
    total = energy(a - mean)
    error = energy(actual - pred)
    p = final(m, ids, x, expand(pred, u, mean))
    oracle = final(m, ids, x, expand(actual, u, mean))
    result = behavior(p, ref, masks)
    projected = behavior(oracle, ref, masks)
    for k, mask in masks.items():
        result[k].update(
            skill=float(1 - error[mask].sum() / variance[mask].sum()),
            capture=float(variance[mask].sum() / total[mask].sum()),
            oracle_top=projected[k]["top"],
            oracle_tv=projected[k]["tv"],
        )
    result["gain_vs_cut"] = paired(p, cut, ref, masks["miss"])
    if u.size(1) == 64:
        distance = reduced_update(x @ u, position_only(compiled))
        pos = final(m, ids, x, expand(distance, u, mean))
        result["position"] = behavior(pos, ref, masks)
        result["gain_vs_position"] = paired(p, pos, ref, masks["miss"])
        result["examples"] = examples(m, ids, ref, two, cut, pos, p, masks["both"])
    return result


def run(m, ids, table, stats, bases):
    test = states(m, ids)
    x, _, a = test
    ref = final(m, ids, x, a)
    cut = final(m, ids, x, torch.zeros_like(a))
    two, seen = lookup(table, ids)
    masks = subsets(ref, two, cut)
    out = dict(
        counts={k: int(v.sum()) for k, v in masks.items()},
        seen=float(seen.double().mean()),
        table=behavior(two, ref, masks),
        cut=behavior(cut, ref, masks),
        mean=behavior(final(m, ids, x, stats[2]), ref, masks),
    )
    print(out["counts"], out["table"]["all"], out["cut"]["miss"], flush=True)
    for name, u in bases.items():
        out[name] = assess(m, ids, stats, test, u, masks, ref, cut, two)
        print(name, out[name]["miss"], out[name]["both"]["top"], flush=True)
    return out


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    source = Path("../ex80/build/fit.npz")
    train = (
        torch.tensor(np.load(source)["ids"]) if source.exists() else stream(m, 8000, 8)
    )
    test = stream(m, 8900, 2)
    assert not set(map(tuple, train.tolist())) & set(map(tuple, test.tolist()))
    table = fit(train, predict(m, train))
    x, w, a = states(m, train[:192])
    stats = (*covariance(x), a.mean((0, 1)))
    candidates = dict(projections(m, stats[1], w))
    bases = {
        "state64": candidates["state"][64],
        "state21": candidates["state"][21],
        "family21": candidates["family"][21],
        "write21": candidates["write"][21],
    }
    rng = torch.Generator().manual_seed(8403)
    for i in range(8):
        bases[f"random{i}"] = torch.linalg.qr(
            torch.randn(128, 64, generator=rng, dtype=x.dtype)
        ).Q
    old = json.loads(Path("../ex80/floor.json").read_text())
    result = {}
    for name, ids in (("poems", test), ("balanced", balanced(8902, 48))):
        print(name, flush=True)
        result[name] = run(m, ids, table, stats, bases)
        for key, label in (("table", "last_two"), ("cut", "no_second_layer_heads")):
            if (
                abs(result[name][key]["all"]["top"] - old[name][label]["agreement"][0])
                > 1e-12
            ):
                raise ValueError(f"{name} {key} differs from ex80")
        Path("hard.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
