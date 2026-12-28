"""A fixed attention writer and a causal fast-weight reader."""

import numpy as np

SPAN = 16
MODES = ("adjacent", "uniform", "selective")
DECAY = 0.96


class Memory:
    modes = MODES
    span = SPAN

    def __init__(self, model, bank):
        self.model = model
        width = bank["lag"].shape[-1]
        q, k = np.split(bank["embedding"] @ bank["bands"][:, -2 * width :], 2, axis=1)
        features = np.column_stack((q, k))
        self.features = features / np.linalg.norm(features, axis=1, keepdims=True).clip(
            1e-12
        )
        self.features[0] = 0
        self.reset()

    def reset(self):
        d = self.features.shape[1]
        self.state = np.zeros((len(self.modes), d, d))
        self.history = []

    def attention(self, token):
        """One row per control. A missing source consumes its position."""
        src = np.asarray(self.history[::-1], dtype=int)
        weights = np.zeros((len(self.modes), len(src)))
        valid = src != 0
        if not token or not valid.any():
            return weights
        weights[0, 0] = valid[0]
        weights[1] = valid / valid.sum()
        logits = self.model.invention.topic[src, token].astype(float)
        for i, lag in enumerate(self.model.lags[: len(src)]):
            logits[i] += lag[src[i], token]
        logits[~valid] = -np.inf
        weights[2] = np.exp(logits - logits.max())
        weights[2] /= weights[2].sum()
        return weights

    def write(self, token):
        weights = self.attention(token)
        keys = weights @ self.features[np.asarray(self.history[::-1], dtype=int)]
        self.state *= DECAY
        self.state += self.features[token][None, :, None] * keys[:, None, :]
        self.history.append(token)
        self.history = self.history[-self.span:]

    def read(self, token):
        # Query before writing the present token. No target enters the read.
        recalled = self.state @ self.features[token]
        recalled /= np.linalg.norm(recalled, axis=1, keepdims=True).clip(1e-12)
        return recalled @ self.features.T

    def outputs(self, prefix):
        base = self.model.predict(prefix)
        signal = self.read(prefix[-1])
        seen = np.unique(prefix)
        scores = base * np.exp(2 * signal)
        scores[:, seen] = 0
        scores *= (1 - base[seen].sum()) / scores.sum(1, keepdims=True)
        scores[:, seen] = base[seen]
        return signal, np.vstack((base, scores))
