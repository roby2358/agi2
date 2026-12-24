"""Select FFN0 units by moving a delimiter, then intervene on unseen Hanzi."""
import json
from pathlib import Path

import numpy as np

from distance import panels, rms_norm
from opening import Daughter, interval, torch


def attention(m, x, layer):
    h = rms_norm(x)
    update = 0
    for i in range(2):
        key = f"layers.{layer}.heads.{i}"
        a = m._scores(h, key, i).softmax(-1)
        update = update + a @ (h @ m.W[key + ".v"].T) @ m.W[key + ".o"].T
    return update


def first(m, ids):
    x = m.embed[ids]
    x = x + attention(m, x, 0)
    return x, (rms_norm(x) @ m.W["layers.0.first"].T).relu()


def observations(m, train):
    grid, _ = panels(m, 1024, train)
    acts = [first(m, batch.flatten(0, 1))[1][:, -1] for batch in grid.split(64)]
    return torch.cat(acts).reshape(len(grid), 4, -1)


def ranking(acts):
    # Fraction of within-panel variation explained by a consistent offset effect.
    centered = acts - acts.mean(1, keepdim=True)
    return centered.mean(0).square().mean(0) / centered.square().mean((0, 1)).clamp_min(1e-15)


def control_group(m, fit, units):
    strength = fit.square().mean((0, 1)).sqrt() * m.W["layers.0.second"].norm(dim=0)
    available = ranking(fit) <= ranking(fit).median()
    available[units] = False
    controls = []
    for unit in units:
        distance = (strength - strength[unit]).abs()
        index = int(distance.masked_fill(~available, torch.inf).argmin())
        available[index] = False
        controls.append(index)
    return controls


def prompts(m, n):
    alphabet = [i for i, c in enumerate(m.vocab) if "\u4e00" <= c <= "\u9fff"]
    pool = np.random.default_rng(8200).permutation(alphabet)[::2]
    rng = np.random.default_rng(8303)
    ids = np.stack([rng.choice(pool, 32, replace=False) for _ in range(n)])
    starts = np.cumsum(np.column_stack([np.zeros(n, int), rng.integers(6, 10, (n, 3))]), 1)
    ids[np.arange(n)[:, None], starts] = m.encode("~，。，")
    return torch.tensor(ids), torch.tensor(starts)


def read(m, residual, update, starts):
    x = residual + update
    x = x + (rms_norm(x) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T
    h = rms_norm(x)
    t = starts[:, -1] + 2
    rows = torch.arange(len(x))
    logits = h[rows, t] @ m.unembed.T + m.W["bias"][t]
    pointer = m._scores(h, "pointer", 2)[rows, t]
    copy = torch.cat([logits, pointer], 1).softmax(1)[:, 384:]
    return gather(copy, starts)


def gather(copy, starts):
    sources = starts[:, :-1, None] + torch.arange(1, 6)
    return copy[torch.arange(len(copy))[:, None, None], sources].sum(1)


def evaluate(m, ids, starts, groups):
    base, act = first(m, ids)
    w = m.W["layers.0.second"].T
    x = base + act @ w
    update = attention(m, x, 1)
    out = {"intact": read(m, x, update, starts),
           "noFF0": read(m, base, attention(m, base, 1), starts)}
    for name, units in groups.items():
        write = act[:, :, units] @ w[units]
        changed = x - write
        altered = attention(m, changed, 1)
        out["remove_" + name] = read(m, changed, altered, starts)
        if name.startswith(("control", "unit")):
            continue
        only = base + write
        out["keep_" + name] = read(m, only, attention(m, only, 1), starts)
        out["attention_only_remove_" + name] = read(m, x, altered, starts)
        out["residual_only_remove_" + name] = read(m, changed, update, starts)
    return out


def summarize(batches):
    slots = {k: torch.cat([b[k] for b in batches]).numpy() for k in batches[0]}
    leads = {k: 100 * (s[:, 2] - s[:, 4]) for k, s in slots.items()}
    peaks = {k: np.log(s[:, 2]) - np.log(s[:, [1, 3]]).mean(1) for k, s in slots.items()}
    results = {}
    for k, s in slots.items():
        ref = "noFF0" if k.startswith("keep_") else "intact"
        results[k] = dict(slots_percent=(100 * s.mean(0)).tolist(),
                          lead_pp=interval(leads[k]), reference=ref,
                          lead_change_pp=interval(leads[k] - leads[ref]),
                          log_peak_change=interval(peaks[k] - peaks[ref]))
        print(k, np.round(results[k]["lead_pp"], 4), np.round(results[k]["lead_change_pp"], 4),
              np.round(results[k]["log_peak_change"], 4))
    for name in ("all", "late"):
        effect = leads["remove_" + name] - leads["remove_control_" + name]
        results["remove_" + name]["vs_control_pp"] = interval(effect)
    return results


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    fit, test = observations(m, True), observations(m, False)
    groups, scores = {}, {}
    for name, start in [("all", 0), ("late", 1)]:
        train_score, test_score = [ranking(a[:, start:]) for a in (fit, test)]
        units = train_score.topk(8).indices.tolist()
        groups[name] = units
        groups["control_" + name] = control_group(m, fit, units)
        scores[name] = {"fit": train_score[units].tolist(), "held": test_score[units].tolist()}
        print(name, units, np.round(scores[name]["held"], 3), flush=True)
    for u in groups["all"]:
        groups[f"unit{u}"] = [u]
    ids, starts = prompts(m, 2000)
    batches = [evaluate(m, a, b, groups) for a, b in zip(ids.split(100), starts.split(100))]
    report = dict(groups=groups, scores=scores, n=len(ids), results=summarize(batches))
    Path("slot_units.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
