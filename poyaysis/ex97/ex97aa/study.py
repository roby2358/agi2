"""One pooled successor space across suffix lengths, with labels only for scoring."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from model import successor_basis as basis
from scipy.special import logsumexp
from corpus import split, words, encode, BUILD, vocabulary
from tokenizers import Tokenizer

RANKS = (4, 8, 16, 32, 64)
GROUPS = (
    "sailor farmer soldier captain",
    "ship boat vessel steamer",
    "mother father child son daughter",
    "sea river ocean lake",
    "hand arm foot head face",
    "sun moon stars sky",
    "red white blue green",
    "hear see feel know",
    "sing speak tell cry",
    "morning evening night day",
)


def observations(poems, tok):
    for poem in poems:
        for line in poem.splitlines():
            row = encode(tok, line)[1:]
            for j in range(1, len(row)):
                yield tuple(row[max(0, j - 5) : j]), row[j]


def structure(keys, labels, freq):
    # Only lexical pieces participate in the boundary probe.
    pool = np.array([i for i, w in enumerate(labels) if w[0].isalpha() and freq[i]])
    ends = np.array([labels[i].endswith("</w>") for i in pool])
    unit = keys[pool] / np.maximum(
        np.linalg.norm(keys[pool], axis=1, keepdims=True), 1e-12
    )
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    nearest = np.argpartition(-sim, 4, axis=1)[:, :5]
    same = ends[nearest] == ends[:, None]
    return dict(
        final=float(same[ends].mean()),
        unfinished=float(same[~ends].mean()),
        balanced=float((same[ends].mean() + same[~ends].mean()) / 2),
    )


def shuffle(events, seed):
    rng = np.random.default_rng(seed)
    bins = defaultdict(list)
    for ctx, t in events:
        bins[ctx[-1], len(ctx)].append(t)
    for group in bins.values():
        rng.shuffle(group)
    return [(ctx, bins[ctx[-1], len(ctx)].pop()) for ctx, _ in events]


def block(events, width, n):
    ids = {}
    rows, cols = [], []
    for ctx, t in events:
        if len(ctx) >= width:
            rows.append(ids.setdefault(ctx[-width:], len(ids)))
            cols.append(t)
    x = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), n))
    x.data = np.log1p(x.data)
    return ids, x


def sweep(gram, ranks):
    # eigh returns eigenvectors in increasing eigenvalue order.
    v, scale = basis(gram, max(ranks))
    for rank in ranks:
        yield rank, v[:, -rank:], scale[-rank:]


def clustering(keys, labels, freq, standalone):
    boundary = structure(keys, labels, freq)
    pieces = {}
    normalized = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12)
    for label in ("wh", "ale</w>", "sail", "or</w>", "daugh", "ter</w>"):
        if label in labels:
            i = labels.index(label)
            order = np.argsort(-(normalized @ normalized[i]), kind="stable")
            pieces[label] = [labels[j] for j in order if j != i and freq[j]][:5]
    keys = keys[standalone]
    labels = [labels[i].removesuffix("</w>") for i in standalone]
    freq = freq[standalone]
    unit = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-12)
    ids = {w: i for i, w in enumerate(labels)}
    groups = {}
    recall = []
    neighbors = {}
    for group in GROUPS:
        members = [ids[w] for w in group.split() if w in ids]
        if len(members) < 2:
            continue
        outside = np.flatnonzero(~np.isin(np.arange(len(labels)), members))
        gaps = []
        hits = []
        for i in members:
            cos = unit @ unit[i]
            order = np.argsort(-cos, kind="stable")
            hits.append(
                np.isin(order[order != i][:10], members).sum() / (len(members) - 1)
            )
            neighbors[labels[i]] = [labels[j] for j in order[order != i][:5]]
            for j in members:
                if i == j:
                    continue
                controls = outside[
                    np.argsort(abs(np.log(freq[outside] / freq[j])), kind="stable")[:32]
                ]
                gaps.append(cos[j] - cos[controls].mean())
        recall.append(np.mean(hits))
        groups[group] = float(np.mean(gaps))
    return dict(
        recall10=float(np.mean(recall)),
        pieces=pieces,
        boundary=boundary,
        margin=float(np.mean(list(groups.values()))),
        groups=groups,
        neighbors=neighbors,
    )


def surprise(rows, targets, v):
    total = 0.0
    for i in range(0, len(targets), 128):
        logits = (rows[i : i + 128] @ v) @ v.T
        y = targets[i : i + 128]
        total += (logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]).sum()
    return float(total / (len(targets) * np.log(2)))


def measure(events, held, labels, freq, standalone):
    n = len(labels)
    gram = np.zeros((n, n))
    selected = sparse.csr_matrix((len(held), n))
    targets = np.array([t for _, t in held])
    for width in range(1, 6):
        ids, x = block(events, width, n)
        gram += (x.T @ x).toarray()
        lookup = np.array(
            [ids.get(c[-width:], -1) if len(c) >= width else -1 for c, _ in held]
        )
        hits = lookup >= 0
        selected = selected.multiply((~hits)[:, None]) + x[
            np.maximum(lookup, 0)
        ].multiply(hits[:, None])
        selected = selected.tocsr()
        if width == 1:
            one = selected
        for rank, v, scale in sweep(gram, RANKS):
            bits = surprise(selected, targets, v)
            yield dict(
                rank=rank,
                width=width,
                contexts=len(ids),
                shared=int((np.diff(x.indptr) > 1).sum()),
                hits=int(hits.sum()),
                one_token_bits=bits if width == 1 else surprise(one, targets, v),
                bits=bits,
                **clustering(v * scale, labels, freq, standalone),
            )


def control(events, n):
    gram = np.zeros((n, n))
    for width in range(1, 6):
        _, x = block(events, width, n)
        gram += (x.T @ x).toarray()
    return sweep(gram, RANKS)


def tokenizer(train):
    BUILD.mkdir(exist_ok=True)
    path = BUILD / "tokens.json"
    tok = Tokenizer.from_file(str(path)) if path.exists() else vocabulary(train)
    return tok


def run():
    train, test = split()
    tok = tokenizer(train)
    labels = [tok.id_to_token(i) for i in range(tok.get_vocab_size())]
    events = list(observations(train, tok))
    held = list(observations(test, tok))
    freq = np.bincount([t for _, t in events], minlength=len(labels))
    seen = set(w for poem in train for w in words(poem))
    standalone = np.array(
        [
            i
            for i, w in enumerate(labels)
            if freq[i]
            and w.endswith("</w>")
            and w[:-4].isalpha()
            and w[:-4] in seen
            and tok.encode(w[:-4]).ids == [i]
        ]
    )
    rows = list(measure(events, held, labels, freq, standalone))
    controls = {rank: [] for rank in RANKS}
    for seed in range(970, 975):
        for rank, v, scale in control(shuffle(events, seed), len(labels)):
            score = clustering(v * scale, labels, freq, standalone)
            controls[rank].append(
                [score["margin"], score["boundary"]["balanced"], score["recall10"]]
            )
    return dict(
        vocab=len(labels),
        standalone=len(standalone),
        train=len(events),
        held=len(held),
        rows=rows,
        controls=controls,
    )


if __name__ == "__main__":
    data = run()
    Path(__file__).with_name("results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    for row in data["rows"]:
        print(
            {k: v for k, v in row.items() if k not in ("groups", "neighbors", "pieces")}
        )
    print(data["controls"])
