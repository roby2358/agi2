"""Compare association and mean changes of the predicted continuation."""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from corpus import split, words
from wordspace import tokenize, V
from geometry import PAIRS, assignment
from material_svd import coefficients, score
from study import unit
from occurrence import donors, make_updates

ROOT = Path(__file__).parent
PROBES = """army winter march drum spring
poet soldier line verse battle
finger bell ring gold sound
music wind air song breath
body love heart blood sweet
farm war field wheat dead
night stage star moon song
book tree leaves words green""".splitlines()


def table(a, b, size):
    return sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(size, size))


def probabilities(c):
    return sparse.diags(1 / np.maximum(1, c.sum(axis=1).A1)) @ c


def evidence(seqs, size):
    # Compress identical (a,b) prefixes before computing their updates.
    a, b, c = np.concatenate(
        [
            np.lib.stride_tricks.sliding_window_view(row, 3)
            for row in seqs
            if len(row) >= 3
        ]
    ).T
    key, rev, n = np.unique(a * size + b, return_inverse=True, return_counts=True)
    left, right = key // size, key % size
    edge = table(
        np.concatenate([s[:-1] for s in seqs]),
        np.concatenate([s[1:] for s in seqs]),
        size,
    )
    next_word = probabilities(edge)
    lag_two = probabilities(table(a, c, size))
    triples = sparse.csr_matrix((np.ones(len(c)), (rev, c)), shape=(len(key), size))
    after = sparse.diags(1 / (n + 8)) @ (triples + 8 * next_word[right])
    pool = probabilities(
        sparse.csr_matrix(
            (n.astype(float), (right, np.arange(len(n)))), shape=(size, len(n))
        )
    )
    return edge, dict(
        change=pool @ (after - next_word[left]),
        fixed=pool @ (after - lag_two[left]),
        successor=next_word,
    )


def association(seqs, size):
    c = sum(
        table(
            np.concatenate([s[:-d] for s in seqs]),
            np.concatenate([s[d:] for s in seqs]),
            size,
        )
        for d in range(1, 9)
    )
    c = (c + c.T).tocoo()
    m = c.sum(0).A1
    c.data = np.maximum(
        0, np.log(c.data * c.sum() / np.maximum(1, m[c.row] * m[c.col]))
    )
    return c.tocsr()


def factor(blocks):
    # Stacking scaled feature blocks sums their trace-normalized word Grams.
    features = sparse.hstack([b / sparse.linalg.norm(b) for b in blocks], format="csr")
    u, s, _ = svds(features, k=64, random_state=98)
    captured = [
        float(np.square(b.T @ u).sum() / sparse.linalg.norm(b) ** 2) for b in blocks
    ]
    return unit(u * np.sqrt(s)), captured


def pairs(seqs, seed, within):
    # Pair without replacement within final word. No target labels in ordering.
    bins = defaultdict(list)
    for poem, seq in enumerate(seqs):
        if len(seq) < 9:
            continue
        for w in np.lib.stride_tricks.sliding_window_view(seq, 9):
            if w[-2] and w[-1]:
                bins[(poem if within else -1, w[-2])].append([*w, poem])
    rng = np.random.default_rng(seed)
    rows = []
    for last in sorted(bins):
        items = rng.permutation(bins[last])
        for i in range(1, len(items), 2):
            if items[i - 1, 8] != items[i, 8]:
                rows.append(items[i - 1 : i + 1])
    return np.array(rows)


def contexts(emb, arr):
    # A common last word adds an identical term to both assignment sums.
    return (emb[arr] * (arr != 0)[..., None]).sum(axis=-2) / arr.shape[-1]


def margins(context, target):
    return np.sum(
        (context[:, 0] - context[:, 1]) * (target[:, 0] - target[:, 1]), axis=-1
    )


def credit(g):
    return (g > 1e-10).astype(float) + 0.5 * (abs(g) <= 1e-10)


def material(emb, vocab, material_word):
    p = PAIRS.copy()
    p[5] = material_word
    x = emb[[vocab[w] for w in p[::2]]]
    ids = np.array([vocab[w] for w in p[1::2]])
    y = emb[ids]
    held = score(coefficients(x, 7) @ y, emb, ids, list(vocab))
    direct = score(x, emb, ids, list(vocab))
    results = []
    for pair in combinations(range(8), 2):
        mask = np.ones(8, bool)
        ix = list(pair)
        mask[ix] = False
        pred = x[ix] @ np.linalg.pinv(x[mask]) @ y[mask]
        results.append([assignment(x[ix], y[ix]), assignment(pred, y[ix])])
    a, b = np.sum(results, axis=0)
    return dict(direct_pairs=float(a), mapped_pairs=float(b), direct=direct, held=held)


def readout(emb, edge):
    # Least squares on observed adjacent known words with fixed ridge.
    e = emb.copy()
    e[0] = 0
    known = edge.copy().tocoo()
    mask = (known.row != 0) & (known.col != 0)
    counts = np.bincount(known.row[mask], minlength=len(e))
    return np.linalg.solve(
        e.T @ (e * counts[:, None]) + np.eye(e.shape[1]), e.T @ (edge @ e)
    )


def ambiguity(emb, cues):
    # Does the common word itself help identify its two readings?
    # Supply the two cue/answer pairs, hide the bridge, rank eight bridges.
    alternatives = emb[cues[:, 2]]
    left = unit(emb[cues[:, 0]] + emb[cues[:, 3]])
    right = unit(emb[cues[:, 1]] + emb[cues[:, 4]])
    affinity = np.minimum(left @ alternatives.T, right @ alternatives.T)
    ranks = 1 + (affinity > affinity.diagonal()[:, None] + 1e-10).sum(1)
    return ranks.tolist()


def test_space(emb, vocab, held, edge):
    x = contexts(emb, held[:, :, :8])
    y = emb[held[:, :, 8]]
    cues = np.array([[vocab[w] for w in p.split()] for p in PROBES])
    cue = emb[cues[:, :2]] + emb[cues[:, 2:3]]
    probe = margins(cue, emb[cues[:, 3:]])
    np.testing.assert_allclose(
        probe, margins(emb[cues[:, :2]], emb[cues[:, 3:]]), atol=1e-12
    )
    out = dict(
        bridge_ranks=ambiguity(emb, cues),
        probes=dict(zip(PROBES, probe.tolist())),
        probe_wins=float(sum(credit(probe))),
        materials={m: material(emb, vocab, m) for m in ["dirt", "soil"]},
    )
    scores = dict(
        direct=credit(margins(x, y)),
        directed=credit(margins(x @ readout(emb, edge), y)),
    )
    return out, scores


def comparison(values, baseline, groups):
    # Paired bootstrap over final-word types, keeping each type's cases together.
    _, idx = np.unique(groups, return_inverse=True)
    totals = np.bincount(idx)
    gains = np.bincount(idx, weights=values - baseline)
    draw = np.random.default_rng(100).integers(len(totals), size=(2000, len(totals)))
    delta = gains[draw].sum(1) / totals[draw].sum(1)
    return dict(
        n=len(values),
        wins=float(values.sum()),
        rate=float(values.mean()),
        gain=float((values - baseline).mean()),
        interval=np.quantile(delta, [0.025, 0.975]).tolist(),
    )


def no_copy(rows):
    return ~(rows[:, :, :8].reshape(-1, 16, 1) == rows[:, None, :, 8]).any((1, 2))


def occurrence_scores(held, emb, own, borrowed):
    target = emb[held[:, :, 8]]
    plain = margins(contexts(emb, held[:, :, :8]), target)
    delta = margins(own, target) / 8
    donor = margins(borrowed, target) / 8
    baseline = credit(plain)
    scores = dict(
        plain=baseline,
        own=credit(plain + delta),
        swapped=credit(plain - delta),
        donor=credit(plain + donor),
        update_only=credit(delta),
    )
    active = np.linalg.norm(own[:, 0] - own[:, 1], axis=1) > 1e-10
    masks = dict(
        all=np.ones(len(held), bool),
        active=active,
        no_copy=no_copy(held),
        same_poem=held[:, 0, 9] == held[:, 1, 9],
        different_poems=held[:, 0, 9] != held[:, 1, 9],
    )
    out = dict(nonzero=int((np.linalg.norm(own, axis=2) > 1e-10).sum()))
    out["scale_check"] = {}
    for k in (0.25, 1, 4, 16, 64):
        out["scale_check"][str(k)] = {
            key: float(credit(plain + k * adjustment).mean())
            for key, adjustment in (
                ("own", delta),
                ("swapped", -delta),
                ("donor", donor),
            )
        }
    for label, mask in masks.items():
        if not mask.any():
            continue
        row = {
            key: comparison(v[mask], baseline[mask], held[mask, 0, 7])
            for key, v in scores.items()
        }
        row["own_vs_donor"] = comparison(
            scores["own"][mask], scores["donor"][mask], held[mask, 0, 7]
        )
        row["own_vs_swap"] = comparison(
            scores["own"][mask], scores["swapped"][mask], held[mask, 0, 7]
        )
        row["improved"] = int(((scores["own"] > baseline) & mask).sum())
        row["worsened"] = int(((scores["own"] < baseline) & mask).sum())
        out[label] = row
    return out


def occurrences(seqs, emb, held, within, vocab):
    prefix = held[:, :, :8].reshape(-1, 8)
    controls = donors(seqs, prefix)
    extra = [s[no_copy(s)] for s in within]
    cues = np.array([[vocab[w] for w in p.split()] for p in PROBES])
    probes = np.zeros((len(cues), 2, 8), dtype=int)
    probes[:, :, 6] = cues[:, :2]
    probes[:, :, 7] = cues[:, 2:3]
    batches = [prefix, controls, probes.reshape(-1, 8)] + [
        s[:, :, :8].reshape(-1, 8) for s in extra
    ]
    cuts = np.cumsum([len(b) for b in batches])[:-1]
    out = {}
    for key, data in make_updates(seqs, emb, np.concatenate(batches)).items():
        own, donor, probe, *others = [
            r.reshape(-1, 2, emb.shape[1]) for r in np.split(data, cuts)
        ]
        row = occurrence_scores(held, emb, own, donor)
        row["probe_effects"] = dict(
            zip(PROBES, margins(probe, emb[cues[:, 3:]]).tolist())
        )
        rates = []
        for s, adjust in zip(extra, others):
            x = contexts(emb, s[:, :, :8])
            y = emb[s[:, :, 8]]
            rates.append(
                [
                    float(credit(margins(x + sign * adjust / 8, y)).mean())
                    for sign in (0, 1, -1, 16, -16)
                ]
            )
        row["within_no_copy_plain_own_swapped_own16_swapped16"] = rates
        out[key] = row
        print(
            key,
            {k: v["rate"] for k, v in row["all"].items() if isinstance(v, dict)},
            flush=True,
        )
    return out


def main():
    train, test = split()
    freq, vocab, seqs = tokenize(train)
    test_seqs = [np.array([vocab.get(w, 0) for w in words(p)], int) for p in test]
    held = pairs(test_seqs, 100, False)
    within = [pairs(test_seqs, seed, True) for seed in range(100, 110)]
    copy = ~no_copy(held)
    same = held[:, 0, 9] == held[:, 1, 9]
    edge, other = evidence(seqs, V)
    a = association(seqs, V)
    blocks = dict(
        association=[a],
        change=[other["change"]],
        joint=[a, other["change"]],
        fixed=[other["fixed"]],
        joint_fixed=[a, other["fixed"]],
        successor=[other["successor"]],
        joint_successor=[a, other["successor"]],
    )
    out = dict(
        train=len(train),
        test=len(test),
        train_words=sum(freq.values()),
        pairs=len(held),
        types=int(len(np.unique(held[:, 0, 7]))),
        spaces={},
    )
    for name, matrices in blocks.items():
        emb, captured = factor(matrices)
        row, scores = test_space(emb, vocab, held, edge)
        row["capture"] = captured
        if name == "association":
            base = scores
            out["occurrences"] = occurrences(seqs, emb, held, within, vocab)
        for key, hits in scores.items():
            row[key] = {}
            for label, mask in [
                ("all", np.ones(len(copy), bool)),
                ("no_copy", ~copy),
                ("same_poem", same),
                ("cross_poem", ~same),
            ]:
                row[key][label] = comparison(
                    hits[mask], base[key][mask], held[mask, 0, 7]
                )
        row["within_repeats"] = []
        for sample in within:
            mask = ~(sample[:, :, :8].reshape(-1, 16, 1) == sample[:, None, :, 8]).any(
                (1, 2)
            )
            subset = sample[mask]
            context = contexts(emb, subset[:, :, :8])
            hits = credit(margins(context, emb[subset[:, :, 8]]))
            row["within_repeats"].append(dict(n=len(hits), rate=float(hits.mean())))
        out["spaces"][name] = row
        print(
            name,
            row["direct"]["all"],
            row["directed"]["all"]["rate"],
            row["probe_wins"],
            flush=True,
        )
    (ROOT / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
