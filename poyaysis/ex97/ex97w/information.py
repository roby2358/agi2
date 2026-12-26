"""KL on a fixed task versus KL between paths through a quotient."""

from itertools import combinations, permutations
import numpy as np
from scipy.special import rel_entr, softmax
from memory import apply, native, encode
from witness import NAMES, OUTSIDE, attention, compile_head, delta, factor
from relation import read, arranged

PARTITIONS = {
    "individual": [0, 1, 2, 3],
    "sense": [0, 0, 1, 1],
    "cross": [0, 1, 0, 1],
    "cross_other": [0, 1, 1, 0],
    "all": [0, 0, 0, 0],
}
ACTIONS = ["heard", "hear", "saw", "see"]


def partition(ids):
    f = np.eye(max(ids) + 1)[ids]
    return f, f.T / f.sum(0)[:, None]


def kl(p, q):
    return np.maximum(0, rel_entr(p, q).sum(-1) / np.log(2))


def expectation(p, q):
    # Each query needs its own candidate surprisal column; take the diagonal.
    a, b = factor(p)
    weights = softmax(a @ b.T / np.sqrt(max(1, a.shape[1])), axis=1)
    return np.diag(weights @ (-np.log2(q)).T)


def evaluate(p, q, bases):
    f, _ = partition(PARTITIONS["sense"])

    def output(weights):
        return np.stack(
            [apply(base, delta(w, ACTIONS)) for base, w in zip(bases, weights)]
        )

    return dict(
        identity=kl(p, q).mean(),
        sense=kl(p @ f, q @ f).mean(),
        vocabulary=kl(output(p), output(q)).mean(),
        attention_ce=expectation(p, q).mean(),
    )


def merge(p, ids, bases):
    # Row convention. F maps fine to coarse, L lifts uniformly within a group.
    f, l = partition(ids)
    coarse = l @ p @ f
    lifted = f @ coarse @ l
    return dict(
        groups=f.shape[1],
        path_kl=kl(p @ f, f @ coarse).mean(),
        **evaluate(p, lifted, bases),
    )


def binary():
    desired = np.array([[0.95, 0.05], [0.05, 0.95]])
    output = {}
    for label, pool, kind in [
        ("known", NAMES[4:], "plain"),
        ("new", OUTSIDE, "plain"),
        ("distractor", NAMES[4:], "distractor"),
    ]:
        losses = []
        for pair in combinations(pool, 2):
            for a, b, queries, records in arranged(pair, kind):
                p = a @ desired @ b.T
                q = read(queries, records, "after_the")
                losses.extend(kl(p, q))
        output[label] = np.mean(losses)
    output["uniform"] = kl(desired, np.full_like(desired, 0.5)).mean()
    return output


def sensitivity(p, bases):
    """Reassign verb forms to each set of fixed prefixes, carrying sense labels with them."""
    panel = []
    for order in permutations(range(4)):
        rows = [bases[i] for i in order]
        panel.append(
            [
                merge(p, PARTITIONS[name], rows)["vocabulary"]
                for name in ("sense", "cross", "cross_other")
            ]
        )
    x = np.array(panel)
    return dict(
        permutations=len(panel),
        mean=x.mean(0).tolist(),
        lowest=int((x.argmin(1) == 0).sum()),
        range=np.stack([x.min(0), x.max(0)]).tolist(),
    )


def experiment():
    names = NAMES[:4]
    p = attention(compile_head(), names, names)
    bases = [
        native(encode(f"years after, the {who} would remember the")) for who in names
    ]
    rows = {k: merge(p, ids, bases) for k, ids in PARTITIONS.items()}
    h = expectation(p, p).mean()
    err = max(abs(r["attention_ce"] - h - r["identity"]) for r in rows.values())
    assert err < 1e-12
    return dict(
        sensitivity=sensitivity(p, bases),
        binary_kl=binary(),
        reference=p.tolist(),
        entropy=h,
        merges=rows,
        max_error=err,
    )
