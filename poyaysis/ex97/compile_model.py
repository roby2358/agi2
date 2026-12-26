"""Calculate the weights from counts, projections and one linear solve per readout."""

import numpy as np
from scipy import sparse
from collections import Counter
from model import HEAD_WIDTH, LINE_CONTEXTS, WINDOW, suffix_codes, successor_basis
from model import PAIR_LIMIT
from corpus import SPECIAL, BUILD, NL, START, V, encode, split, vocabulary
from model import D, T, forward, norm, unit


def windows(sequences):
    # Preserve the earlier window for the frozen subexperiments.
    yield from chunks(sequences, T, 32)


def chunks(sequences, window, overlap):
    for ids, y, valid, _ in indexed_chunks(sequences, window, overlap):
        yield ids, y, valid


def indexed_chunks(sequences, window, overlap):
    rows = []
    for k, seq in enumerate(sequences):
        start = 0
        while start < len(seq) - 1:
            left = max(0, start - overlap)
            end = min(left + window, len(seq) - 1)
            rows.append((seq[left : end + 1], start - left, k, left))
            start = end
    rows.sort(key=lambda row: len(row[0]))
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        size = len(batch[-1][0]) - 1
        ids = np.zeros((len(batch), size + 1), dtype=int)
        mask = np.zeros((len(batch), size), dtype=bool)
        for j, (row, offset, _, _) in enumerate(batch):
            ids[j, : len(row)] = row
            mask[j, offset : len(row) - 1] = True
        yield ids[:, :-1], ids[:, 1:], mask, [
            (k, left, len(row) - 1) for row, _, k, left in batch
        ]


def basis(matrix, width):
    # Fixed range sketch followed by an eigendecomposition in the small space.
    r = np.random.default_rng(97).standard_normal((matrix.shape[1], width + 24))
    q, _ = np.linalg.qr(matrix @ r)
    q, _ = np.linalg.qr(matrix @ (matrix.T @ q))
    u, s, _ = np.linalg.svd(q.T @ matrix, full_matrices=False)
    return (q @ u[:, :width]) * np.sqrt(s[:width])


def statistics(sequences):
    pairs = np.zeros((V, V))
    topic = np.zeros_like(pairs)
    for seq in sequences:
        np.add.at(pairs, (seq[:-1], seq[1:]), 1)
        for d in range(2, 17):
            np.add.at(topic, (seq[:-d], seq[d:]), 1 / d)
    p = (pairs.sum(0) + 0.01) / (pairs.sum() + 0.01 * V)
    # Add eight observations distributed according to the vocabulary prior.
    lift = np.log1p(pairs / (8 * p)) - np.log1p(pairs.sum(1, keepdims=True) / 8)
    topic = topic + topic.T
    ppmi = np.maximum(
        0, np.log((topic + 1e-9) / (topic.sum(1, keepdims=True) * p + 1e-8))
    )
    return p, lift, ppmi


def embedding(tok, lift, ppmi):
    x = np.zeros((V, D), "f")
    x[:, :80] = norm(basis(lift - lift.mean(1, keepdims=True), 80))
    x[:, 80:104] = norm(basis(ppmi, 24))
    # 104:120 is an empty register for retrieved predecessor information.
    x[:, 120] = 1
    x[NL, 121] = 2
    x[2:6, 122] = 2
    x[START, 123] = 2
    x[:, 124] = [2 * tok.id_to_token(i).endswith("</w>") for i in range(V)]
    x[:, 125] = (x[:, 124] == 0) * 2
    x[:, 126] = np.linalg.norm(lift, axis=1).clip(0, 80) / 40
    x[:, 127] = x[:, 121] + x[:, 122]
    return x


def routing(structure, content):
    # Factor score maps into separate previous and current key halves.
    q, k = np.zeros((2, 2, D, D), "f")
    eye = np.eye(D)
    q[0, :, :64] = eye[:, :64]
    k[0, :, :64] = 0.65 * structure * eye[:, :64]
    q[0, :, 64:88] = eye[:, 80:104]
    k[0, :, 64:88] = 0.6 * content * eye[:, 80:104]
    q[1, :, :4] = eye[:, 120:124]
    k[1, :, :4] = 9 * structure * eye[:, 120:124]
    q[1, :, 4:64] = eye[:, :60]
    k[1, :, 4:64] = 0.75 * content * eye[:, :60]
    q[1, 120, 64] = 1
    k[1, 127, 64] = 6 * structure
    return q, k, value_writes(structure, content)


def value_writes(structure, content):
    v = np.zeros((2, D, D), "f")
    v[0, :16, 104:120] = 0.5 * np.eye(16)
    v[0, 80:104, 80:104] = 0.15 * content * np.eye(24)
    v[1, 80:104, 80:104] = 0.35 * np.eye(24)
    v[1, 121:124, 121:124] = 0.1 * structure * np.eye(3)
    return v


def make_block(embed, structure, content, ff):
    q, k, v = routing(structure, content)
    return np.stack([q, k, v, feed_forward(embed, structure, content, ff)])


def feed_forward(embed, structure, content, ff):
    # Positive and negative detectors for leading context and structure axes.
    _, _, axes = np.linalg.svd(embed[:, :104], full_matrices=False)
    features = np.zeros((D, 64), "f")
    features[:104, :40] = axes[:40].T * content
    features[104:, 40:] = np.eye(24) * structure
    first = np.column_stack([features, -features])
    # Different gains preserve the ReLU nonlinearity.
    second = ff * np.vstack([0.2 * features.T, -0.05 * features.T])
    return np.stack([first, second])


def readout(seqs, model, lift):
    # Accumulate sufficient statistics for ridge projection onto smoothed
    # conditional log odds. No candidate is ever scored during compilation.
    gram = np.zeros((D, D))
    sums = np.zeros((V, D))
    for ids, _, valid in chunks(seqs, WINDOW, WINDOW // 2):
        h = forward(ids, model)[0][valid].astype(float)
        gram += h.T @ h
        np.add.at(sums, ids[valid], h)
    return np.linalg.solve(gram + 10 * np.eye(D), sums.T @ lift).astype("f")


class Relations:
    """Sparse suffix counts and exact incremental log-count cross-products."""

    def __init__(self, size):
        self.size = size
        self.rows = [{} for _ in range(max(LINE_CONTEXTS))]
        self.grams = np.zeros((2, size, size))

    def matrix(self, rows, codes):
        ptr = [0]
        cols = []
        values = []
        for key in codes:
            counts = rows.get(key, {})
            cols.extend(counts)
            values.extend(counts.values())
            ptr.append(len(cols))
        return sparse.csr_matrix(
            (np.array(values, float), cols, ptr), shape=(len(codes), self.size)
        )

    def add(self, seqs):
        # Each update can contain one line or a batch of complete poems.
        changes = [{} for _ in self.rows]
        for seq in seqs:
            for width, codes in suffix_codes(
                np.asarray(seq, dtype=np.int64)[None, :-1]
            ):
                delta = changes[width - 1]
                for key, t in zip(codes[0], seq[width:]):
                    if key and t not in (START, NL):
                        delta.setdefault(int(key), Counter())[int(t)] += 1
        for width, (rows, delta) in enumerate(zip(self.rows, changes), 1):
            if not delta:
                continue
            old = self.matrix(rows, delta).log1p()
            for key, counts in delta.items():
                if key in rows:
                    rows[key].update(counts)
                else:
                    rows[key] = counts
            new = self.matrix(rows, delta).log1p()
            diff = (new.T @ new - old.T @ old).tocoo()
            self.grams[int(width > 2), diff.row, diff.col] += diff.data

    def compile(self, rank):
        # Each query and key receives rank**.25 to cancel scaled attention.
        bases = [
            successor_basis(g, rank)[0] for g in (self.grams[0], self.grams.sum(0))
        ]
        scale = rank**0.25
        model = {"keys": (np.stack(bases) * scale).astype("f")}
        for width, rows in enumerate(self.rows, 1):
            codes = np.array(sorted(rows), dtype=np.int64)
            x = self.matrix(rows, codes)
            n = x.sum(1).A1
            model[f"codes{width}"] = codes
            model[f"mix{width}"] = (
                np.ones_like(n) if width == 1 else n / (n + 8)
            ).astype("f")
            x.data = np.log1p(x.data)
            for h, limit in enumerate(LINE_CONTEXTS):
                if width <= limit:
                    model[f"q{h}_{width}"] = (x @ bases[h] * scale).astype("f")
        return model


def add_pairs(counts, seqs, limit):
    """One unit per directed occurrence, independent of distance."""
    for seq in seqs:
        tokens = np.asarray(seq)
        if len(tokens) and tokens[0] == START:
            tokens = tokens[1:]
        for lag in range(1, min(limit + 1, len(tokens))):
            np.add.at(counts, (tokens[:-lag], tokens[lag:]), 1)


PAIR_RULE = "positive"


def pair_scores(counts, rule):
    """Rows are earlier sources, columns are later destinations."""
    scores = np.log1p(counts.astype(float))
    if rule == "raw":
        return scores
    if rule not in ("positive", "signed"):
        raise ValueError(f"Unknown pair rule {rule}")
    mass = counts.sum()
    if mass:
        expected = np.outer(counts.sum(1).astype(float), counts.sum(0)) / mass
        scores -= np.log1p(expected)
    if rule == "positive":
        np.maximum(scores, 0, out=scores)
    return scores


def pair_factors(counts, rank, rule):
    # Center across possible sources for each destination: the softmax
    # runs over earlier positions. source = key, destination = query.
    rows = pair_scores(counts, rule).T
    rows[:, START] = 0
    basis = successor_basis(rows.T @ rows, rank)[0]
    scale = rank**0.25
    return (rows @ basis * scale).astype("f"), (basis * scale).astype("f")


def compile_relations(seqs):
    relations = Relations(V)
    pairs = np.zeros((V, V), np.int64)
    for start in range(0, len(seqs), 32):
        batch = seqs[start : start + 32]
        relations.add(batch)
        add_pairs(pairs, batch, PAIR_LIMIT)
    print("Observed contexts", *[len(r) for r in relations.rows], flush=True)
    model = relations.compile(HEAD_WIDTH)
    model["pair_total"] = pairs.sum()
    model["pair_distinct"] = np.count_nonzero(pairs)
    print(
        "Ordered pairs",
        model["pair_total"],
        "distinct",
        model["pair_distinct"],
        flush=True,
    )
    return model, pairs


def compile_shared(seqs, tok):
    prior, lift, ppmi = statistics(seqs)
    embed = embedding(tok, lift, ppmi)
    pointer = np.zeros((2, D, D), "f")
    pointer[0, :, :64] = np.eye(D)[:, :64]
    pointer[1] = pointer[0] * 1.05
    model, pairs = compile_relations(seqs)
    # Preserve the two residual writes of the original loop exactly.
    writes = value_writes(1, 1)
    ff = feed_forward(embed, 1, 1, 1)
    values = np.zeros((3, D, HEAD_WIDTH), "f")
    out = np.zeros((3, HEAD_WIDTH, D), "f")
    for h, w in enumerate(writes):
        active = np.flatnonzero(np.any(w, axis=0))
        values[h, :, : len(active)] = w[:, active]
        out[h, : len(active)] = np.eye(D)[active]
    # The pair head writes the average of the topical coordinates it retrieves.
    values[2, 80:104, :24] = np.eye(24)
    out[2, :24, 80:104] = 0.35 * np.eye(24)
    model.update(
        embed=embed,
        pointer=pointer,
        bias=np.log(prior).astype("f"),
        route=np.array([0, 0]),
        values=values,
        out=out,
        ff=ff,
    )
    # The same coordinates describe a phrase value and a potential successor.
    topics = basis(ppmi, HEAD_WIDTH)
    topics = unit(topics - topics.mean(0)).astype("f")
    topics[: len(SPECIAL) + 1] = 0
    salience = np.minimum(1, np.sqrt(0.001 / prior)).astype("f")
    topics *= salience[:, None]
    return model, pairs, lift, topics, salience


def compile_head(seqs, shared, rule):
    base, pairs, lift, topics, salience = shared
    queries, keys = pair_factors(pairs, HEAD_WIDTH, rule)
    model = dict(
        base,
        pair_rule=rule,
        pair_queries=queries,
        keys=np.concatenate([base["keys"], keys[None]]),
    )
    model["read"] = readout(seqs, model, lift)
    model.update(topics=topics, salience=salience)
    return model


def main():
    BUILD.mkdir(exist_ok=True)
    train, test = split()
    tok = vocabulary(train)
    seqs = [np.array(encode(tok, poem)) for poem in train]
    print(len(train), len(test), sum(map(len, seqs)), flush=True)
    model = compile_head(seqs, compile_shared(seqs, tok), PAIR_RULE)
    np.savez(BUILD / "loop.npz", **model)
    print("Whitman · three 64-dimensional heads", flush=True)


if __name__ == "__main__":
    main()
