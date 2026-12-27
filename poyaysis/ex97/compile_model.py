"""Calculate the weights from counts, projections and one linear solve per readout."""

import numpy as np
from scipy import sparse
from collections import Counter
from experience import compile_experience
from roles import compile_roles
from model import HEAD_WIDTH, SHORT, WINDOW, suffix_codes, successor_basis
from model import (
    PAIR_LIMIT,
    input_state,
    write_pass,
    relation_maps,
    relation_queries,
    token_context,
    poem_state,
)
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


def embedding(lift, ppmi):
    x = np.zeros((V, D), "f")
    x[:, :80] = norm(basis(lift - lift.mean(1, keepdims=True), 80))
    x[:, 80:104] = norm(basis(ppmi, 24))
    # 104:120 is an empty register for retrieved predecessor information.
    x[:, 120] = 1
    x[NL, 121] = 2
    x[2:6, 122] = 2
    x[START, 123] = 2
    x[:, 124] = np.maximum(lift.max(1), 0) / 4
    x[:, 125] = np.maximum(lift.max(0), 0) / 4
    x[:, 126] = np.linalg.norm(lift, axis=1).clip(0, 80) / 40
    x[:, 127] = x[:, 121] + x[:, 122]
    return x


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


def contextual_chunks(seqs, model):
    traces = None
    if "topics" in model:
        traces = [poem_state(s[None, :-1], model)[0] for s in seqs]
    for ids, y, valid, locations in indexed_chunks(seqs, WINDOW, WINDOW // 2):
        active = model
        if traces is not None:
            batch = np.zeros((*ids.shape, traces[0].shape[-1]), "f")
            for j, (k, left, n) in enumerate(locations):
                batch[j, :n] = traces[k][left : left + n]
            active = dict(model, trace=batch)
        yield ids, y, valid, active


def readout(seqs, model, lift):
    # Accumulate sufficient statistics for ridge projection onto smoothed
    # conditional log odds. No candidate is ever scored during compilation.
    gram = np.zeros((D, D))
    sums = np.zeros((V, D))
    for ids, _, valid, active in contextual_chunks(seqs, model):
        h = forward(ids, active)[0][valid].astype(float)
        gram += h.T @ h
        np.add.at(sums, ids[valid], h)
    return np.linalg.solve(gram + 10 * np.eye(D), sums.T @ lift).astype("f")


def count_matrix(rows, codes, size):
    ptr = [0]
    cols = []
    values = []
    for key in codes:
        counts = rows.get(key, {})
        cols.extend(counts)
        values.extend(counts.values())
        ptr.append(len(cols))
    return sparse.csr_matrix(
        (np.array(values, float), cols, ptr), shape=(len(codes), size)
    )


class Relations:
    """Sparse suffix counts and exact incremental log-count cross-products."""

    def __init__(self, size):
        self.size = size
        self.rows = [{} for _ in range(SHORT)]
        self.grams = np.zeros((size, size))

    def matrix(self, rows, codes):
        return count_matrix(rows, codes, self.size)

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
            self.update(rows, delta)

    def update(self, rows, delta):
        old = self.matrix(rows, delta).log1p()
        for key, counts in delta.items():
            if key in rows:
                rows[key].update(counts)
            else:
                rows[key] = counts
        new = self.matrix(rows, delta).log1p()
        diff = (new.T @ new - old.T @ old).tocoo()
        self.grams[diff.row, diff.col] += diff.data

    def compile(self, rank):
        # Each query and key receives rank**.25 to cancel scaled attention.
        keys = successor_basis(self.grams, rank)[0]
        scale = rank**0.25
        model = {"keys": (keys[None] * scale).astype("f")}
        for width, rows in enumerate(self.rows, 1):
            codes = np.array(sorted(rows), dtype=np.int64)
            x = self.matrix(rows, codes)
            n = x.sum(1).A1
            model[f"codes{width}"] = codes
            model[f"mix{width}"] = (
                np.ones_like(n) if width == 1 else n / (n + 8)
            ).astype("f")
            x.data = np.log1p(x.data)
            model[f"query{width}"] = (x @ keys * scale).astype("f")
        return model


def add_pairs(counts, seqs, limit):
    """One unit per directed occurrence, independent of distance."""
    for seq in seqs:
        tokens = np.asarray(seq)
        if len(tokens) and tokens[0] == START:
            tokens = tokens[1:]
        for lag in range(1, min(limit + 1, len(tokens))):
            np.add.at(counts, (tokens[:-lag], tokens[lag:]), 1)


PAIR_RULE = "raw"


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
    gram = np.zeros((len(rows), len(rows)))
    for block in np.array_split(rows, 8):
        gram += block.T @ block
    basis = successor_basis(gram, rank)[0]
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
    return model, pairs, relations


def successor_contrast(relations, model, topics):
    """Compare what follows (u,t) with what follows t, in topic coordinates."""

    def centroid(width):
        counts = relations.matrix(relations.rows[width - 1], model[f"codes{width}"])
        return (counts @ topics) / np.maximum(counts.sum(1).A, 1)

    single = np.zeros_like(topics)
    single[model["codes1"] - 1] = centroid(1)
    current = model["codes2"] % (V + 1) - 1
    return (centroid(2) - single[current]).astype("f")


def transition_space(seqs, topics, rank=32):
    """Right singular vectors of adjacent token differences, streamed by poem."""
    gram = np.zeros((topics.shape[1],) * 2)
    for ids in seqs:
        valid = (ids[:-1] >= len(SPECIAL)) & (ids[1:] >= len(SPECIAL))
        delta = np.diff(topics[ids].astype(float), axis=0)[valid]
        gram += delta.T @ delta
    _, axes = np.linalg.eigh(gram)
    return (topics @ axes[:, -rank:]).astype("f")


def compile_bridge(seqs):
    """Keep one exact, sparse distribution of middle IDs per endpoint pair."""
    rows = {}
    for seq in seqs:
        for a, b, c in zip(seq, seq[1:], seq[2:]):
            if min(a, b, c) > NL:
                rows.setdefault(int(a) * V + int(c), Counter())[int(b)] += 1
    codes = np.array(sorted(rows), dtype=np.int64)
    counts = count_matrix(rows, codes, V)
    support = counts.sum(1).A1
    return dict(
        bridge_ptr=np.searchsorted(codes, np.arange(V + 1) * V),
        bridge_right=codes % V,
        bridge_prior=np.log(support).astype("f"),
        bridge_values=counts.multiply((1 / support)[:, None]).astype("f").tocsr(),
    )


def compile_shared(seqs):
    prior, lift, ppmi = statistics(seqs)
    embed = embedding(lift, ppmi)
    pointer = np.zeros((2, D, D), "f")
    pointer[0, :, :64] = np.eye(D)[:, :64]
    pointer[1] = pointer[0] * 1.05
    model, pairs, relations = compile_relations(seqs)
    topics = unit(basis(ppmi, HEAD_WIDTH)).astype("f")
    topics[: len(SPECIAL) + 1] = 0
    topics *= np.minimum(1, np.sqrt(0.001 / prior))[:, None]
    # Put contextual topic shifts into the same register as static topics.
    topic_in = np.linalg.solve(
        topics.T @ topics + np.eye(HEAD_WIDTH), topics.T @ embed[:, 80:104]
    )
    model.update(
        embed=embed,
        pointer=pointer,
        bias=np.log(prior).astype("f"),
        route=np.array([0, 0]),
        ff=feed_forward(embed, 1, 1, 1),
        topics=topics,
        transition=transition_space(seqs, topics),
        topic_in=topic_in.astype("f"),
        contrast=successor_contrast(relations, model, topics),
    )
    model.update(compile_bridge(seqs))
    return model, pairs, lift


def compile_messages(seqs, model):
    """Learn the topical part of each write by a single joint projection."""
    gram = np.zeros((3 * D, 3 * D))
    cross = np.zeros((3 * D, 24))
    for ids, targets, valid in chunks(seqs, WINDOW, WINDOW // 2):
        x = norm(input_state(ids, model, token_context(ids, model)))
        maps = relation_maps(ids, model, relation_queries(ids, model))
        rows = np.concatenate([x, maps[0] @ x, maps[1] @ x], axis=-1)[valid].astype(
            float
        )
        gram += rows.T @ rows
        cross += rows.T @ model["embed"][targets[valid], 80:104]
    # Control for the current token, already available through the residual.
    fit = np.linalg.solve(gram + 10 * np.eye(len(gram)), cross)
    values = np.zeros((2, D, HEAD_WIDTH), "f")
    out = np.zeros((2, HEAD_WIDTH, D), "f")
    for h, gain in enumerate((0.15, 0.35)):
        sl = slice((h + 1) * D, (h + 2) * D)
        op, g = fit[sl], gram[sl, sl]
        energy = np.sum(op * (g @ op))
        scale = gain * np.sqrt(np.trace(g[80:104, 80:104]) / max(energy, 1e-12))
        values[h, :, :24] = scale * op
        out[h, :24, 80:104] = np.eye(24)
    # Reserve a structural write for local predecessor evidence.
    values[0, :16, 24:40] = 0.5 * np.eye(16)
    out[0, 24:40, 104:120] = np.eye(16)
    return values, out


def compile_addresses(seqs, model):
    """Express the four corpus address factors in first-pass state coordinates."""
    gram = np.zeros((D, D))
    cross = np.zeros((D, 4 * HEAD_WIDTH))
    for ids, _, valid in chunks(seqs, WINDOW, WINDOW // 2):
        q = relation_queries(ids, model)
        maps = relation_maps(ids, model, q)
        x = input_state(ids, model, token_context(ids, model))
        state = norm(write_pass(x, maps, model))[valid].astype(float)
        targets = np.concatenate(
            [
                q[0][valid],
                q[1][valid],
                model["keys"][0][ids[valid]],
                model["keys"][1][ids[valid]],
            ],
            axis=1,
        )
        gram += state.T @ state
        cross += state.T @ targets
    return np.linalg.solve(gram + 10 * np.eye(D), cross).astype("f")


def compile_head(seqs, shared, rule):
    base, pairs, lift = shared
    queries, keys = pair_factors(pairs, HEAD_WIDTH, rule)
    model = dict(
        base,
        pair_rule=rule,
        pair_queries=queries,
        keys=np.concatenate([base["keys"], keys[None]]),
    )
    model["values"], model["out"] = compile_messages(seqs, model)
    model["addresses"] = compile_addresses(seqs, model)
    model["read"] = readout(seqs, model, lift)
    # Express possible futures in the same coordinates as the running topic.
    # A source topic votes for later tokens through the long head's factors.
    topic = model["topics"].astype(float)
    project = np.linalg.solve(topic.T @ topic + np.eye(HEAD_WIDTH), topic.T @ keys)
    future = queries @ project.T / np.sqrt(HEAD_WIDTH)
    # Cap the new vote at the strength of the token's own topic.
    model["advance"] = (
        unit(future) * np.linalg.norm(topic, axis=1, keepdims=True)
    ).astype("f")
    return model


def main():
    BUILD.mkdir(exist_ok=True)
    train, test = split()
    tok = vocabulary(train)
    seqs = [np.array(encode(tok, poem)) for poem in train]
    print(len(train), len(test), sum(map(len, seqs)), flush=True)
    model = compile_head(seqs, compile_shared(seqs), PAIR_RULE)
    model.update(compile_experience(tok, train))
    model.update(compile_roles(tok))
    values = model.pop("bridge_values")
    np.savez(
        BUILD / "loop.npz",
        **model,
        middle_ptr=values.indptr,
        middle_ids=values.indices,
        middle_prob=values.data,
    )
    print("Whitman · short, bridge and long · 64 dimensions each", flush=True)


if __name__ == "__main__":
    main()
