"""Passage-level 2nd-order binding state B(H) in ex117a's 6-step loop."""

import sys
from itertools import islice
from pathlib import Path

import numpy as np

EX117A = Path(__file__).resolve().parent.parent / "ex117a"
EX117 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EX117A))
sys.path.insert(0, str(EX117))

from bridge import WINDOW, unit
from dialogue import (
    END,
    START,
    SPAN,
    TRAIN,
    Draft,
    Model as BaseModel,
    render,
    segments,
    words,
)
from loop import BUDGET, GAIN, controller, difference, raw_stories


def build_binding_matrix(model, tokens, max_lag=5):
    """Build passage-local 2nd-order binding matrix B(H) in R^{d x d}.

    B(H) = sum_{i, 1<=d<=max_lag} (1/d) * idf(w_i) * idf(w_{i+d}) * e_i e_{i+d}^T,
    normalized by Frobenius norm. Purely calculated from the current passage.
    """
    dim = model.embedding.shape[1]
    ids = [model.index[w] for w in tokens[-WINDOW:] if w in model.index]
    if len(ids) < 2:
        return np.zeros((dim, dim))

    embs = model.embedding[ids]
    # Weight by IDF^2 so content-word bindings dominate over function words
    w_idf = model.idf[ids] ** 2
    weighted = embs * w_idf[:, None]

    B = np.zeros((dim, dim))
    n = len(ids)
    for lag in range(1, min(max_lag, n - 1) + 1):
        # Outer product sum: weighted[:-lag].T @ weighted[lag:]
        B += (1.0 / lag) * (weighted[:-lag].T @ weighted[lag:])

    norm = np.linalg.norm(B)
    return B / norm if norm > 1e-8 else B


def query_binding(model, B, recent_tokens, symmetric=False):
    """Query local binding matrix B(H) with the last 3 known tokens in the draft."""
    dim = model.embedding.shape[1]
    ids = [model.index[w] for w in recent_tokens[-3:] if w in model.index]
    if not ids or np.linalg.norm(B) < 1e-8:
        return np.zeros(dim)

    embs = model.embedding[ids]
    # Recency * IDF weighting for the local query
    recency = np.arange(1, len(ids) + 1, dtype=float)
    weights = recency * (1.0 + model.idf[ids])
    q = unit(weights @ embs)

    if symmetric:
        out = q @ (B + B.T)
    else:
        out = q @ B
    return unit(out)


class BindingModel(BaseModel):
    """Extends ex117a Model with passage-level 2nd-order binding memory B(H)."""

    def construct_bound(
        self, query, B, draws, prefix, reader, bind_weight=0.0, symmetric=False
    ):
        row = [START, START]
        for u in draws:
            key = tuple(row[-2:])
            terms, keys, bias, ids = self.banks.get(key, self.banks[key[-1:]])
            logits = keys @ (4 * query) + bias
            if self.bridge:
                logits = logits + 3 * (self.bridge.dest[ids] @ reader(prefix + row[2:]))
            if bind_weight != 0.0:
                b_vec = query_binding(self, B, prefix + row[2:], symmetric=symmetric)
                logits = logits + bind_weight * (keys @ b_vec)
            cdf = np.exp(logits - logits.max()).cumsum()
            word = terms[np.searchsorted(cdf / cdf[-1], u, side="right")]
            if word == END:
                break
            row.append(word)
        return row[2:]

    def run_bound(self, turns, target, draws, prefix, mode="baseline", bind_weight=2.0):
        """Run the 6-step loop with optional 2nd-order binding state B(H).

        Modes:
        - baseline: exact ex117a continuous 64-token loop
        - bind_dir: directed B(H), query = q @ B(H)
        - bind_sym: symmetric B(H) + B(H)^T
        - bind_strong: symmetric with higher weight (bind_weight * 1.5)
        """
        before = self.context(turns)
        planned = difference(self.context(turns + [target]), before)
        query = target.copy()

        if mode == "baseline":
            B = None
            w, sym = 0.0, False
        elif mode == "bind_dir":
            B = build_binding_matrix(self, prefix)
            w, sym = bind_weight, False
        elif mode == "bind_sym":
            B = build_binding_matrix(self, prefix)
            w, sym = bind_weight, True
        elif mode == "bind_strong":
            B = build_binding_matrix(self, prefix)
            w, sym = bind_weight * 1.5, True
        else:
            raise ValueError(f"Unknown mode: {mode}")

        drafts = []
        for sample in draws:
            row = self.construct_bound(
                query, B, sample, prefix[-WINDOW:], self.stream.prediction, w, sym
            )
            after = self.context(turns + [self.observe(row)])
            residual = difference(difference(after, before), planned)
            update, weights = controller(residual)
            drafts.append(Draft(row, float(np.linalg.norm(residual))))
            if weights[0] >= weights[1]:
                break
            query = query - GAIN * update
        return min(drafts, key=lambda d: d.error), drafts


def load_model():
    stream = raw_stories()
    train = [segments(s) for s in islice(stream, TRAIN)]
    return BindingModel(train, joint=True), stream


class BindingChat:
    def __init__(self, model, mode="bind_sym", bind_weight=2.0):
        self.model = model
        self.mode = mode
        self.bind_weight = bind_weight
        self.history = []
        self.tokens = []
        self.rng = np.random.default_rng(117)

    def reply(self, text):
        m = self.model
        line = words(text)
        self.tokens = (self.tokens + line)[-WINDOW:]
        self.history.append(m.observe(line))
        self.history = self.history[-4:]
        target = m.project(m.context(self.history), np.arange(len(m.keys)))
        best, drafts = m.run_bound(
            self.history,
            target,
            self.rng.random((BUDGET, SPAN)),
            self.tokens,
            mode=self.mode,
            bind_weight=self.bind_weight,
        )
        self.tokens = (self.tokens + best.row)[-WINDOW:]
        self.history.append(m.observe(best.row))
        self.history = self.history[-4:]
        return best, drafts
