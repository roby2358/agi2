"""Keep ex97's loop and linear solve, adapting size and character features."""

import numpy as np
from streams import BUILD, split, train_codecs, segments
from compile_model import basis, norm, D, windows, forward, feed_forward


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


def statistics(seqs, size):
    pairs = np.zeros((size, size))
    context = np.zeros_like(pairs)
    for seq in seqs:
        np.add.at(pairs, (seq[:-1], seq[1:]), 1)
        for d in range(2, min(17, len(seq))):
            np.add.at(context, (seq[:-d], seq[d:]), 1 / d)
    prior = (pairs.sum(0) + 0.01) / (pairs.sum() + 0.01 * size)
    lift = np.log1p(pairs / (8 * prior)) - np.log1p(pairs.sum(1, keepdims=True) / 8)
    context += context.T.copy()
    ppmi = np.maximum(
        0, np.log((context + 1e-9) / (context.sum(1, keepdims=True) * prior + 1e-8))
    )
    return prior, lift, ppmi


def embedding(labels, lift, ppmi):
    x = np.zeros((len(labels), D), "f")
    x[:, :80] = norm(basis(lift - lift.mean(1, keepdims=True), 80))
    x[:, 80:104] = norm(basis(ppmi, 24))
    x[:, 120] = 1
    x[:, 121] = [2 * ("\n" in s) for s in labels]
    x[:, 122] = [2 * any(c in s for c in ",.!?") for s in labels]
    x[0, 123] = 2
    x[:, 124] = [2 * s[-1].isspace() for s in labels]
    x[:, 125] = 2 - x[:, 124]
    x[:, 126] = np.linalg.norm(lift, axis=1).clip(0, 80) / 40
    x[:, 127] = x[:, 121] + x[:, 122]
    return x


def compile_loop(codec, seqs):
    p, lift, ppmi = statistics(seqs, len(codec.labels))
    embed = embedding(codec.labels, lift, ppmi)
    return compile_embedding(seqs, p, lift, embed)


def compile_embedding(seqs, p, lift, embed):
    """Compile the same loop and readout for a supplied embedding."""
    pointer = np.zeros((2, D, D), "f")
    pointer[0, :, :64] = np.eye(D)[:, :64]
    pointer[1] = 1.05 * pointer[0]
    model = dict(embed=embed, pointer=pointer, bias=np.log(p).astype("f"), route=[0, 0])
    model["0"] = make_block(embed, 1, 1, 1)
    gram = np.zeros((D, D))
    sums = np.zeros((len(p), D))
    for ids, _, valid in windows(seqs):
        h = forward(ids, model)[0][valid].astype(float)
        gram += h.T @ h
        np.add.at(sums, ids[valid], h)
    model["read"] = np.linalg.solve(gram + 10 * np.eye(D), sums.T @ lift).astype("f")
    return model


def descriptor_variants(model, seqs):
    # The loop already reads these RMS-normalized coordinates. Tie the
    # vocabulary contribution to the same descriptors without refitting.
    features = model["embed"][:, 80:104]
    counts = np.bincount(np.concatenate(seqs), minlength=len(features))
    order = np.argsort(-counts[1:], kind="stable") + 1
    rng = np.random.default_rng(971)
    shuffled = np.arange(len(features))
    for start in range(0, len(order), 64):
        band = order[start : start + 64]
        shuffled[band] = rng.permutation(band)
    for name, indices in [("E", np.arange(len(features))), ("F", shuffled)]:
        read = model["read"].copy()
        read[80:104] += features[indices].T / np.sqrt(features.shape[1])
        yield name, dict(model, read=read)


def main():
    BUILD.mkdir(exist_ok=True)
    train, _ = split()
    for name, codec, passages in train_codecs(train):
        seqs = [
            np.array([0] + ids) for text in passages for ids in segments(codec, text)
        ]
        print(
            name,
            len(codec.labels),
            len(seqs),
            sum(len(x) - 1 for x in seqs),
            flush=True,
        )
        model = compile_loop(codec, seqs)
        np.savez(BUILD / f"{name}.npz", **model)
        if name == "D":
            for variant, weights in descriptor_variants(model, seqs):
                np.savez(BUILD / f"{variant}.npz", **weights)


if __name__ == "__main__":
    main()
