"""Do nearby output columns predict recognition on matched prompts?"""

import json
from pathlib import Path

import numpy as np

from families import ANCHORS, Daughter, normalize, poems, profile, torch
from induction import probes


def matched(m):
    """Pair the same frames, varying the cue for the last character."""
    rng = np.random.default_rng(8301)
    pronouns = m.encode("我你妳她們他")
    pool = [i for i, c in enumerate(m.vocab) if "一" <= c <= "鿿" and i not in pronouns]
    a = np.stack([rng.choice(pool, 16, replace=False) for _ in range(1024)])
    spare = a[:, 0].copy()
    a[:, 0] = m.id["~"]
    a[:, 11] = m.id["，"]
    b = a.copy()
    b[:, [11, 14]] = a[:, [14, 11]]
    c = a.copy()
    c[:, -1] = rng.choice(pronouns, len(a))
    d = a.copy()
    d[:, -1] = spare
    return {
        "opening": (torch.tensor(b), torch.tensor(a)),
        "pronoun": (torch.tensor(c), torch.tensor(a)),
        "other": (torch.tensor(d), torch.tensor(a)),
        "induction": probes(m),
    }


def responses(m, ids):
    batches = []
    for batch in ids.split(128):
        cache = {}
        m.forward(batch, cache)
        batches.append(torch.stack([cache[f"layers.{l}.mlp"][:, -1] for l in range(2)]))
    return torch.cat(batches, dim=1)


def neighbors(w):
    v = normalize(w)
    cosine = v.T @ v
    cosine.fill_diagonal_(-torch.inf)
    pos = cosine.topk(3).indices
    cosine.fill_diagonal_(torch.inf)
    neg = cosine.topk(3, largest=False).indices
    return pos.numpy(), neg.numpy()


def association(matrix, positive, negative):
    # Shuffle neuron identities jointly across rows and columns for the null.
    rng = np.random.default_rng(8302)
    labels = np.stack([np.arange(128)] + [rng.permutation(128) for _ in range(500)])

    def mean(idx):
        return matrix[labels[:, :, None], labels[:, idx]].mean((1, 2))

    plus, minus = mean(positive), mean(negative)
    gap = plus - minus
    return dict(
        aligned=float(plus[0]),
        opposed=float(minus[0]),
        gap=float(gap[0]),
        null95=np.quantile(gap[1:], [0.025, 0.975]).tolist(),
    )


def match_inputs(inputs, pos, neg):
    # Same anchor and nearly equal input cosine. Require a close match.
    anchors, targets, controls = [], [], []
    for i in range(len(inputs)):
        available = set(range(len(inputs))) - {i} - set(pos[i]) - set(neg[i])
        for j in pos[i]:
            other = min(available, key=lambda k: (abs(inputs[i, k] - inputs[i, j]), k))
            if abs(inputs[i, other] - inputs[i, j]) <= 0.01:
                available.remove(other)
                anchors.append(i)
                targets.append(j)
                controls.append(other)
    return anchors, targets, controls


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    profiles, *_ = profile(m, poems())
    changes = {
        name: responses(m, a) - responses(m, b) for name, (a, b) in matched(m).items()
    }
    report = {}
    for layer, p in enumerate(profiles):
        pos, neg = neighbors(m.W[f"layers.{layer}.second"])
        matrices = {
            "input": p["inputs"].T @ p["inputs"],
            "activity": p["raw"],
            "within": p["within"],
        }
        for name, d in changes.items():
            unit = normalize(d[layer])
            matrices[name] = unit.T @ unit
        summary = {k: association(v.numpy(), pos, neg) for k, v in matrices.items()}
        for name, s in summary.items():
            print(
                layer,
                name,
                round(s["aligned"], 3),
                round(s["opposed"], 3),
                np.round(s["null95"], 3),
            )
        a, b, c = match_inputs(matrices["input"].numpy(), pos, neg)
        matched_means = {
            name: [float(matrix[a, b].mean()), float(matrix[a, c].mean())]
            for name, matrix in matrices.items()
        }
        print("matched", len(a), matched_means)
        selected = {}
        for l, u in ANCHORS:
            if l != layer:
                continue
            group = np.r_[u, pos[u], neg[u]]
            selected[u] = dict(
                units=group.tolist(),
                responses={
                    name: (
                        d[layer, :, group].mean(0)
                        / d[layer, :, group].square().mean(0).sqrt().clamp_min(1e-12)
                    ).tolist()
                    for name, d in changes.items()
                },
            )
        report[layer] = dict(
            summary=summary, selected=selected, matched=matched_means, n_pairs=len(a)
        )
    Path("recognition.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
