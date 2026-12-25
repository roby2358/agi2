"""Calculate the weights from counts, projections and one linear solve per readout."""

import numpy as np
from corpus import BUILD, NL, START, V, encode, split, vocabulary
from model import D, T, forward, norm


def windows(sequences):
    # One count per target. Carry up to 32 initial tokens across chunk boundaries.
    rows = []
    for seq in sequences:
        start = 0
        while start < len(seq) - 1:
            left = max(0, start - 32)
            end = min(left + T, len(seq) - 1)
            rows.append((seq[left : end + 1], start - left))
            start = end
    rows.sort(key=lambda row: len(row[0]))
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        size = len(batch[-1][0]) - 1
        ids = np.zeros((len(batch), size + 1), dtype=int)
        mask = np.zeros((len(batch), size), dtype=bool)
        for j, (row, offset) in enumerate(batch):
            ids[j, : len(row)] = row
            mask[j, offset : len(row) - 1] = True
        yield ids[:, :-1], ids[:, 1:], mask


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
    q, k, v = np.zeros((3, 2, D, D), "f")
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
    v[0, :16, 104:120] = 0.5 * np.eye(16)
    v[0, 80:104, 80:104] = 0.15 * content * np.eye(24)
    v[1, 80:104, 80:104] = 0.35 * np.eye(24)
    v[1, 121:124, 121:124] = 0.1 * structure * np.eye(3)
    return q, k, v


def make_block(embed, structure, content, ff):
    q, k, v = routing(structure, content)
    # Positive and negative detectors for leading context and structure axes.
    _, _, axes = np.linalg.svd(embed[:, :104], full_matrices=False)
    features = np.zeros((D, 64), "f")
    features[:104, :40] = axes[:40].T * content
    features[104:, 40:] = np.eye(24) * structure
    first = np.column_stack([features, -features])
    # Different gains preserve the ReLU nonlinearity.
    second = ff * np.vstack([0.2 * features.T, -0.05 * features.T])
    return np.stack([q, k, v, np.stack([first, second])])


def readout(seqs, model, lift):
    # Accumulate sufficient statistics for ridge projection onto smoothed
    # conditional log odds. No candidate is ever scored during compilation.
    gram = np.zeros((D, D))
    sums = np.zeros((V, D))
    for ids, _, valid in windows(seqs):
        h = forward(ids, model)[0][valid].astype(float)
        gram += h.T @ h
        np.add.at(sums, ids[valid], h)
    return np.linalg.solve(gram + 10 * np.eye(D), sums.T @ lift).astype("f")


def main():
    BUILD.mkdir(exist_ok=True)
    train, test = split()
    tok = vocabulary(train)
    seqs = [np.array(encode(tok, poem)) for poem in train]
    print(len(train), len(test), sum(map(len, seqs)), flush=True)
    prior, lift, ppmi = statistics(seqs)
    embed = embedding(tok, lift, ppmi)
    pointer = np.zeros((2, D, D), "f")
    pointer[0, :, :64] = np.eye(D)[:, :64]
    pointer[1] = pointer[0] * 1.05
    routes = {
        "loop": ([0, 0], [(1, 1, 1)]),
        "untied": ([0, 1], [(1, 0, 1), (0, 1, 1)]),
        "local": ([0], [(1, 0, 1)]),
        "noff": ([0, 0], [(1, 1, 0)]),
    }
    for name, (route, specs) in routes.items():
        model = dict(
            embed=embed, pointer=pointer, bias=np.log(prior).astype("f"), route=route
        )
        for i, spec in enumerate(specs):
            model[str(i)] = make_block(embed, *spec)
        model["read"] = readout(seqs, model, lift)
        np.savez(BUILD / name, **model)
        print(name, flush=True)


if __name__ == "__main__":
    main()
