"""Compare each proposed contrast with every balanced split of its characters."""

from itertools import combinations
from directions import (
    GROUPS,
    ROOT,
    SOURCE,
    Daughter,
    torch,
    np,
    json,
    states,
    factors,
    project,
)


def splits():
    for group in combinations(range(1, 8), 3):
        a = [0, *group]
        yield a, [i for i in range(8) if i not in a]


def evaluate(m, l, r, groups, seed):
    chars = "".join(groups)
    rng = np.random.default_rng(seed)
    pool = [c for c in m.vocab if c.isalpha() and c not in chars]
    # Average over both placements of each source and four new backgrounds.
    values = []
    pairs = list(combinations(range(8), 2))
    for _ in range(4):
        base = ["~", *rng.choice(pool, 15, replace=False)]
        for slot in range(2):
            texts = []
            for a, b in pairs:
                for i, j in [(a, b), (b, a)]:
                    base[3 + slot], base[9 + slot] = chars[i], chars[j]
                    for ch in chars:
                        base[-1] = ch
                        texts.append("".join(base))
            ids = torch.tensor([m.encode(s) for s in texts])
            q, k = project(m, states(m, ids)[0])
            query = q[:, -1]
            delta = k[:, 4] - k[:, 10]
            v = (
                torch.cat(
                    [(query @ l) * (delta @ r), (query * delta).sum(1, keepdim=True)], 1
                )
                / 128**0.5
            )
            v = v.reshape(len(pairs), 2, 8, 25)
            values.append(((v[:, 0] - v[:, 1]) / 2).numpy())
    cube = np.zeros((8, 8, 2, 8, 25))
    mean = np.mean(np.array(values).reshape(4, 2, 28, 8, 25), 0)
    for j, (a, b) in enumerate(pairs):
        cube[a, b] = mean[:, j]
        cube[b, a] = -cube[a, b]
    trials = []
    for left, right in splits():
        # Compare other members only. Neither candidate occurs as a query.
        effects = []
        for a in left:
            for b in right:
                x = cube[a, b]
                effects.append(
                    (
                        x[:, [i for i in left if i != a]].mean(1)
                        - x[:, [j for j in right if j != b]].mean(1)
                    )
                    / 2
                )
        trials.append(np.mean(effects, 0))
    scores = np.stack(trials)
    return dict(
        effect=scores[0].tolist(),
        rank=(1 + (np.abs(scores[1:]) > np.abs(scores[0])).sum(0)).tolist(),
    )


def main():
    m = Daughter.load("../ex76")
    texts = json.loads((SOURCE / "histories.json").read_text())
    ids = torch.tensor([m.encode(t) for t in texts[:96]])
    l, r = factors(*project(m, states(m, ids)[0]))
    results = {
        name: evaluate(m, l[:, :24], r[:, :24], groups, 8910 + i)
        for i, (name, groups) in enumerate(GROUPS.items())
    }
    (ROOT / "partitions.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
