"""Compare frozen rules with re-estimation on accumulated hypotheses."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex10"))
from world import encode, evaluate, learn, propose, train, world

OUT = Path(__file__).parent


def iterate(seed, mode, w):
    names, d, s, t, *_ = world(seed)
    rows = [r.copy() for r in s]
    proofs = [{x: {x} for x in r} for r in rows]
    traces = [[] for _ in rows]
    rules = learn(d)
    for generation in range(1, 17):
        if generation > 1 and mode == "fixed-low":
            rules = learn(d, 0.64)
        elif generation > 1 and mode != "fixed":
            rules = learn(d + rows, 0.64 if mode == "permissive" else 0.78)
        batch = [propose(r, rules) for r in rows]
        fresh = list(map(set, batch))
        n, good, _, _ = evaluate(fresh, rows, t)
        deep = 0
        for i, b in enumerate(batch):
            for fact, (confidence, support, body) in b.items():
                roots = set.union(*(proofs[i][a] for a in body))
                proofs[i][fact] = roots
                deep += len(roots) >= 3
                traces[i].append(
                    [
                        generation,
                        fact,
                        body,
                        sorted(roots),
                        confidence,
                        support,
                        fact in t[i],
                    ]
                )
            rows[i].update(b)
        pred = [r - a for r, a in zip(rows, s)]
        # Refit geometry each generation. Only symbolic hypotheses feed back.
        vocab, y, _ = train(d, s, pred)
        mask = encode(s, vocab) == 0
        mse = ((y - encode(t, vocab))[mask] ** 2).mean()
        confidence = sum(v[0] for b in batch for v in b.values()) / n if n else ""
        w.writerow(
            [
                seed,
                mode,
                generation,
                n,
                good,
                deep,
                confidence,
                *evaluate(pred, s, t),
                mse,
            ]
        )
        if not n:
            break
    if seed == 0 and mode == "fixed":
        i = max(
            range(len(rows)), key=lambda i: max(map(len, proofs[i].values()), default=0)
        )
        (OUT / "chain.json").write_text(
            json.dumps(
                {"name": names[i], "visible": sorted(s[i]), "steps": traces[i]},
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    with (OUT / "results.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "seed",
                "mode",
                "generation",
                "new",
                "valid",
                "roots3",
                "confidence",
                "total",
                "correct",
                "precision",
                "recall",
                "mse",
            ]
        )
        for seed in range(5):
            for mode in ["fixed", "refit", "fixed-low", "permissive"]:
                iterate(seed, mode, w)
