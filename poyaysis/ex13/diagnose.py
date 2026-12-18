"""Post hoc diagnostic. Does constraining the output vocabulary rescue transfer?"""

import functools
import operator

from inspect_heads import forward, save
from train import CACHE, get_context, model, np, prompts, t, world


@t.no_grad()
def diagnose(key):
    _ids, _g, _pair, splits, table = world(int(key[1]), key[0])
    net = model()
    net.load_state_dict(t.load(CACHE / f"{key}-10000.pt", weights_only=True))
    gen = t.Generator().manual_seed(357)
    rows = []
    for d in range(2):
        a = t.tensor(splits[2][8 * d : 8 * d + 8]).repeat(32)
        y = table[a, 3]
        x = prompts(a, 3, gen, True)
        logits, _data = forward(net, x)
        opposite = t.arange(32) + 32 * (1 - d)
        unseen = t.tensor(
            np.r_[
                splits[1][(1 - d) * 4 : (2 - d) * 4],
                splits[2][(1 - d) * 8 : (2 - d) * 8],
            ]
        )
        pred = logits.argmax(1)
        # Distinguish domain selection from identifying the correct entity.
        rows.append(
            {
                "run": key,
                "direction": d,
                "copy": float((pred == a).float().mean()),
                "opposite": float(t.isin(pred, opposite).float().mean()),
                "seen": float(t.isin(pred, t.tensor(splits[0])).float().mean()),
                "unseen_only": float(
                    (unseen[logits[:, unseen].argmax(1)] == y).float().mean()
                ),
                "right_domain": float(
                    (opposite[logits[:, opposite].argmax(1)] == y).float().mean()
                ),
                "rank": float(
                    1 + (logits > logits.gather(1, y[:, None])).float().sum(1).mean()
                ),
            }
        )
    # Evaluate full permutations by following the observed directed cycle
    # forward from just one known training pair. Applicable to the clean ring.
    if key[0] == "A":
        left = int(splits[0][0])
        right = int(table[left, 3])
        recovered = {}
        for _ in range(32):
            recovered[left] = right
            left = int(table[left, 0])
            right = int(table[right, 0])
        assert len(recovered) == 32 and all(
            recovered[j] == int(table[j, 3]) for j in splits[2][:8]
        )
    return rows


if __name__ == "__main__":
    with get_context("fork").Pool(4) as pool:
        save(
            "diagnostics.csv",
            functools.reduce(
                operator.iadd,
                pool.map(diagnose, [k + str(s) for k in "ABCDE" for s in range(5)]),
                [],
            ),
        )
