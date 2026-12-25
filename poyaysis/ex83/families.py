"""Test whether related output columns also imply related recognition."""

import json
from pathlib import Path

import numpy as np
from induction import probes
from prediction_slots import clauses
from data import Daughter, torch, draw
from relations import relation_control

ANCHORS = [(0, 33), (0, 43), (0, 85), (1, 58), (1, 78)]


def poems():
    source = Path("../ex80/build/test.npz")
    if source.exists():
        return torch.from_numpy(np.load(source)["ids"])
    m = Daughter.load("../ex76")
    return torch.cat([draw(m, 8020 + i, 96) for i in range(2)])


def center_by_id(x, tokens):
    sums = x.new_zeros(384, x.size(1))
    sums.index_add_(0, tokens, x)
    means = sums / tokens.bincount(minlength=384).clamp_min(1)[:, None]
    return x - means[tokens]


def normalize(x):
    return x / x.norm(dim=0).clamp_min(1e-15)


def correlations(x):
    h = normalize(x - x.mean(0))
    return h.T @ h


def select(w, anchor, strength):
    directions = normalize(w)
    cos = directions[:, anchor] @ directions
    order = [u for u in cos.argsort(descending=True).tolist() if u != anchor]
    nearby = order[:3] + order[:-4:-1]
    available = set(order) - set(nearby)
    controls = []
    for unit in nearby:
        match = min(
            available, key=lambda i: (abs(float(strength[unit] - strength[i])), i)
        )
        controls.append(match)
        available.remove(match)
    return nearby, controls, cos


def intervene(m, layer, anchor, mute, replacement):
    weights = m.W.copy()
    key = f"layers.{layer}.second"
    w = weights[key].clone()
    w[:, mute] = 0
    if replacement is not None:
        direction = w[:, replacement]
        sign = torch.sign(direction @ w[:, anchor])
        w[:, anchor] = sign * direction * (w[:, anchor].norm() / direction.norm())
    weights[key] = w
    return Daughter(weights, {"config": m.c, "vocab": m.vocab})


def profile(m, ids):
    cache = {}
    reference = m.forward(ids, cache).exp()
    boundary = torch.isin(ids, torch.tensor(m.encode("~，。！？\n")))
    valid = ~boundary & (ids != 1) & (ids != m.id[" "])
    opening = torch.zeros_like(boundary)
    opening[:, 1:] = boundary[:, :-1]
    pronoun = torch.isin(ids, torch.tensor(m.encode("我你妳她們他")))
    repeated = (ids[:, :, None] == ids[:, None, :]).tril(-1).any(-1)
    features = torch.stack([opening, pronoun, repeated], 2).double()
    train = valid.clone()
    train[64:] = False
    held = valid.clone()
    held[:64] = False
    result = []
    for layer in range(2):
        w = m.W[f"layers.{layer}.second"]
        all_acts = cache[f"layers.{layer}.mlp"]
        strength = all_acts[train].square().mean(0).sqrt() * w.norm(dim=0)
        x = all_acts[held]
        centered = center_by_id(x, ids[held])
        feat = features[held]
        raw_features = normalize(x - x.mean(0)).T @ normalize(feat - feat.mean(0))
        within = normalize(centered).T @ normalize(center_by_id(feat, ids[held]))
        result.append(
            dict(
                strength=strength,
                raw=correlations(x),
                within=correlations(centered),
                inputs=normalize(m.W[f"layers.{layer}.first"].T),
                features=torch.cat([raw_features, within[:, [0, 2]]], 1),
            )
        )
    return result, reference[64:], held[64:], opening[64:], pronoun[64:]


def interval(x):
    m = float(x.mean())
    half = float(1.96 * x.std() / len(x) ** 0.5)
    return [m, m - half, m + half]


def diagnostics(m, ids, reference, valid, opening, pronoun):
    p = m.forward(ids).exp()
    change = (p - reference).abs().sum(2) / 2
    means = (change * valid).sum(1) / valid.sum(1).clamp_min(1)
    stats = {
        "tv": float(change[valid].mean()),
        "top": float((p.argmax(2) == reference.argmax(2)).double().mean()),
    }
    for name, mask in [("opening", opening), ("pronoun", pronoun)]:
        stats[name] = [
            float(change[valid & mask].mean()),
            float(change[valid & ~mask].mean()),
        ]
    return stats, means


def structure(m, grid):
    ids, starts = grid
    cache = {}
    m.forward(ids, cache)
    a = cache["copy"][torch.arange(len(ids)), starts[:, -1] + 2]
    index = starts[:, :-1, None] + torch.arange(1, 6)
    slots = a[torch.arange(len(ids))[:, None, None], index].sum(1)
    return 100 * (slots[:, 2] - slots[:, 4])


def induction(m, pair):
    ids = torch.cat(pair)
    p = m.forward(ids)[:, -1]
    a, b = p.gather(1, ids[:, [5, 15]]).chunk(2)
    return ((a[:, 0] > a[:, 1]).double() + (b[:, 1] > b[:, 0]).double()) / 2


def describe(anchor, units, cos, p):
    neighbors = {}
    for u in units:
        neighbors[u] = dict(
            cosine=float(cos[u]),
            input_cosine=float(p["inputs"][:, anchor] @ p["inputs"][:, u]),
            activity=float(p["raw"][anchor, u]),
            within=float(p["within"][anchor, u]),
            features=p["features"][u].tolist(),
            strength=float(p["strength"][u]),
        )
    return neighbors


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    ids = poems()
    profiles, *evaluation = profile(m, ids)
    matrices = np.stack(
        [
            m.W[f"layers.{l}.{key}"].numpy()
            for l, key in [(0, "second"), (0, "first"), (1, "first"), (1, "second")]
        ]
    )
    cross = relation_control(matrices)
    print("Full precision", cross["observed"], flush=True)
    grid = tuple(torch.tensor(x) for x in clauses(m, 1024))
    pair = probes(m)
    lead = structure(m, grid)
    hits = induction(m, pair)
    result = dict(
        precision=cross,
        baseline=dict(lead=interval(lead), induction=interval(hits)),
        families={},
    )
    for layer, anchor in ANCHORS:
        label = f"L{layer}.{anchor}"
        p = profiles[layer]
        near, control, cos = select(
            m.W[f"layers.{layer}.second"], anchor, p["strength"]
        )
        best = max(near, key=lambda u: abs(float(cos[u])))
        info = describe(anchor, [anchor] + near + control, cos, p)
        print(
            label,
            [
                (u, round(info[u]["cosine"], 2), round(info[u]["within"], 2))
                for u in near
            ],
            flush=True,
        )
        arms = {
            "anchor": ([anchor], None),
            "neighbors": (near, None),
            "family": ([anchor] + near, None),
            "control": ([anchor] + control, None),
            "substitute": ([], best),
            "distant": ([], min(control, key=lambda u: abs(float(cos[u])))),
        }
        data = dict(near=near, control=control, units=info, arms={})
        errors = {}
        for name, (mute, replacement) in arms.items():
            arm = intervene(m, layer, anchor, mute, replacement)
            record, errors[name] = diagnostics(arm, ids[64:], *evaluation)
            record["replacement"] = replacement
            if name in ("family", "control", "anchor"):
                record["lead_change"] = interval(structure(arm, grid) - lead)
                record["induction_change"] = interval(induction(arm, pair) - hits)
            data["arms"][name] = record
            print(
                name,
                round(record["tv"], 5),
                record.get("lead_change", [])[:1],
                flush=True,
            )
        data["family_vs_control"] = interval(errors["family"] - errors["control"])
        data["substitute_vs_silence"] = interval(
            errors["substitute"] - errors["anchor"]
        )
        result["families"][label] = data
        Path("results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
