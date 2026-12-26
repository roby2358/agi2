"""Only evaluation calls C. The port has no access to reference outputs."""

import subprocess
import json
import numpy as np
from constants import ROOT, Constants, V
from procedure import Poem


def reference(rows):
    raw = subprocess.check_output(
        [ROOT / "build/export", str(rows.shape[1])],
        input=rows.astype(np.int32).tobytes(),
    )
    return np.exp(np.frombuffer(raw, dtype=float).reshape(*rows.shape, V))


def run(book, row):
    poem = Poem(book)
    return [poem.append(c) for c in row]


def compare(p, q):
    tv = np.abs(p - q).sum(-1) / 2
    return dict(
        n=tv.size,
        match=int((p.argmax(-1) == q.argmax(-1)).sum()),
        mean_tv=float(tv.mean()),
        max_tv=float(tv.max()),
    )


def comparison_panel():
    import sys

    sys.path.insert(0, str(ROOT.parent))
    from data import Daughter, draw, torch

    model = Daughter.load("../ex76")
    ids = torch.cat([draw(model, seed, 96) for seed in (8140, 8141)])
    exact = torch.cat([model.forward(batch).exp() for batch in ids.split(32)])
    return ids.numpy(), exact.numpy()


def main():
    book = Constants()
    ordinary, exact = comparison_panel()
    rng = np.random.default_rng(804)
    stress = rng.integers(0, V, (32, 64))
    stress[:, 0] = 0
    stress[:, 10:15] = stress[:, 9:10]
    stress[:, 60:] = stress[:, 59:60]
    rows = np.vstack((ordinary, stress))
    ref = reference(rows)
    predictions = []
    winners = []
    guard = []
    for row in rows:
        steps = run(book, row)
        predictions.append([s.probabilities() for s in steps])
        winners.append(
            [
                [
                    s.proposal.argmax(),
                    (s.proposal + s.correction).argmax(),
                    (s.proposal + s.correction + s.topic).argmax(),
                ]
                for s in steps
            ]
        )
        guard.append([s.fallback for s in steps])
    p = np.array(predictions)
    n = len(ordinary)
    a, b, c = np.array(winners[:n]).transpose(2, 0, 1)
    final = p[:n].argmax(-1)
    target = exact.argmax(-1)
    changes = {}
    for name, x, y in [("context", a, b), ("topic", b, c), ("copy", c, final)]:
        changes[name] = dict(
            flips=int((x != y).sum()),
            gained=int(((x != target) & (y == target)).sum()),
            lost=int(((x == target) & (y != target)).sum()),
            matches=int((y == target).sum()),
        )
    results = dict(
        proposal_matches=int((a == target).sum()),
        changes=changes,
        discrete=compare(p[:n], ref[:n]),
        stress=compare(p[n:], ref[n:]),
        triples=compare(p[np.array(guard)], ref[np.array(guard)]),
        daughter=compare(p[:n], exact),
        changed_after_proposal=int((a != p[:n].argmax(-1)).sum()),
        ordinary_fallbacks=int(np.sum(guard[:n])),
    )
    print(results)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
