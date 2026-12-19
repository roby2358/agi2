"""Three active heads and a ReLU dictionary in a 768-wide residual stream."""

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
WIDTH = 768
DIM = 64
LAGS = 3
MARGIN = 0.1


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)


def compile_heads(tokenizer, words, geometry):
    rng = np.random.default_rng(56)
    embedding = np.zeros((8192, WIDTH), dtype="f")
    embedding[:, :DIM] = rng.choice([-0.125, 0.125], (8192, DIM))
    # Token identity, position, three lag slots, then the 128-D role vector.
    patterns = []
    labels = []
    for index, word in enumerate(words):
        ids = tokenizer.encode(word).ids
        if len(ids) == 1:
            embedding[ids[0], 320:448] = geometry[index]
        elif len(ids) <= LAGS:
            patterns.append(list(reversed(ids)) + [-1] * (LAGS - len(ids)))
            labels.append(index)
    assert len(labels) <= 3072
    frequencies = rng.uniform(-np.pi, np.pi, DIM // 2)
    return dict(
        embedding=embedding,
        frequencies=frequencies,
        patterns=np.array(patterns),
        labels=np.array(labels),
        words=np.array(words),
        geometry=geometry,
    )


class Reader:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(HERE / "bpe.json"))
        with np.load(HERE / "model.npz") as data:
            self.__dict__.update(data)
        # Expand only nonzero blocks of the two feed-forward matrices.
        keys = self.embedding[self.patterns, :DIM].copy()
        keys[self.patterns == -1] = 0
        self.keys = keys.reshape(len(keys), -1)
        self.lengths = (self.patterns >= 0).sum(1)
        self.values = self.geometry[self.labels]
        self.index = {word: i for i, word in enumerate(self.words)}
        self.positions = self.position(np.arange(1024))
        self.query = np.stack([self.rotation(lag) for lag in range(LAGS)])

    def position(self, indices):
        phase = np.outer(indices, self.frequencies)
        return np.concatenate([np.cos(phase), np.sin(phase)], axis=1).astype("f")

    def rotation(self, lag):
        # F_lag maps the position row p(t) to p(t-lag).
        c = np.diag(np.cos(lag * self.frequencies))
        s = np.diag(np.sin(lag * self.frequencies))
        return np.block([[c, -s], [s, c]]).astype("f")

    def forward(self, ids, ends):
        """Evaluate requested rows of one causal layer. No span lengths supplied."""
        x = self.embedding[ids].copy()
        x[:, 64:128] = self.positions[: len(ids)]
        out = x[ends].copy()
        for lag, rotation in enumerate(self.query):
            query = out[:, 64:128] @ rotation * 12
            logits = query @ x[:, 64:128].T / np.sqrt(DIM)
            logits[np.arange(len(ids)) > ends[:, None]] = -np.inf
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            start = 128 + lag * DIM
            out[:, start : start + DIM] += weights @ x[:, :DIM]
        return out

    def decode(self, out, heads=LAGS):
        width = heads * DIM
        scores = out[:, 128 : 128 + width] @ self.keys[:, :width].T
        # Remove the same slots from the expected score for ablations.
        bias = np.minimum(self.lengths, heads).astype("f") - MARGIN
        active = np.maximum(scores - bias, 0) / MARGIN
        return active, out[:, 320:448] + active @ self.values

    def inspect(self, text):
        encoding = self.tokenizer.encode(text)
        if not 1 <= len(encoding.ids) <= 1024:
            raise ValueError("Enter 1 to 1024 tokens.")
        ends = np.array(
            [i for i, token in enumerate(encoding.tokens) if token.endswith("</w>")]
        )
        output = self.forward(encoding.ids, ends)
        active, vectors = self.decode(output)
        start = 0
        for end, row, vector in zip(ends, active, vectors):
            pieces = encoding.tokens[start : end + 1]
            start = end + 1
            if not vector.any():
                yield f"{' + '.join(pieces)} → no compiled role"
                continue
            scores = self.geometry @ unit(vector)
            best = np.argsort(-scores)[:4]
            if row.any():
                index = self.labels[row.argmax()]
            else:
                index = self.index[pieces[0].removesuffix("</w>")]
            neighbors = [self.words[i] for i in best if i != index][:3]
            yield f"{' + '.join(pieces)} → {self.words[index]} · nearby roles: {', '.join(neighbors)}"
