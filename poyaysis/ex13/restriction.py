"""Exploratory conditional test. Give each model the 12 unused opposite names."""

from inspect_heads import save
from train import CACHE, get_context, model, np, t, world


@t.no_grad()
def check(key):
    *_, splits, table = world(int(key[1]), key[0])
    net = model()
    net.load_state_dict(t.load(CACHE / f"{key}-10000.pt", weights_only=True))
    scores = []
    full = []
    # Both source positions, with no distractor. Collapse templates before testing.
    for d in [0, 1]:
        a = t.tensor(splits[2][8 * d : 8 * d + 8]).repeat(2)
        test = t.tensor(splits[2][8 * (1 - d) : 8 * (2 - d)])
        val = t.tensor(splits[1][4 * (1 - d) : 4 * (2 - d)])
        assert t.equal(table[a[:8], 3], test)
        pos = t.arange(2).repeat_interleave(8)
        x = t.full((16, 4), 70)
        x[t.arange(16), pos] = a
        x[:, 2] = 67
        x[:, 3] = 68 + pos
        logits = net(x)[:, -1]
        full.append(float((logits.argmax(1) == table[a, 3]).float().mean()))
        pred = logits[:, t.cat([test, val])].argmax(1)
        delta = (pred[:, None] == t.arange(8)).float().reshape(2, 8, 8).mean(0).numpy()
        scores.append(delta.T if d else delta)
    return np.mean(scores, 0), np.mean(full)


def evaluate(kinds, start, name):
    rng = np.random.default_rng(265)
    with get_context("fork").Pool(4) as pool:
        scores = pool.map(
            check, [k + str(s) for k in kinds for s in range(start, start + 5)]
        )
    result = []
    matrices, raw = zip(*scores, strict=True)
    for k, block, full in zip(
        kinds,
        np.split(np.array(matrices), len(kinds)),
        np.split(np.array(raw), len(kinds)),
        strict=True,
    ):
        obs = np.trace(block, axis1=1, axis2=2) / 8
        null = np.zeros(100000)
        for m in block:
            perm = rng.random((len(null), 8)).argsort(1)
            null += m[np.arange(8), perm].mean(1) / 5
        result.append(
            {
                "world": k,
                "full": full.mean(),
                "scores": " ".join(map(str, obs)),
                "accuracy": float(obs.mean()),
                "null": null.mean(),
                "p": (1 + (null >= obs.mean() - 1.0e-7).sum()) / (1 + len(null)),
            }
        )
    save(name, result)


if __name__ == "__main__":
    evaluate("ABCDE", 0, "restriction.csv")
    evaluate("AD", 5, "replication.csv")
