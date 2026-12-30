"""Open-vs-closed state (ex118a) integrated into ex117a's 6-step loop."""

import sys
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
    load as _base_load,
    render,
    segments,
    words,
)
from loop import BUDGET, GAIN, attention, controller, difference, raw_stories


def open_closed_state(model, raw_turns, turn_vecs):
    """Compute orthogonalized open state o_perp from ex118a.

    Tokens in earlier turns are marked 'closed' to the extent that later turns
    already align with them (max positive cosine with later turn vectors).
    Tokens in the latest turn have closure 0 (fully open).
    Returns o_perp = unit(o - (o . c) c), where o and c are IDF-weighted sums.
    """
    n_turns = len(raw_turns)
    if n_turns == 0:
        return np.zeros(model.embedding.shape[1])

    dim = model.embedding.shape[1]
    open_acc = np.zeros(dim)
    closed_acc = np.zeros(dim)

    for t, row in enumerate(raw_turns):
        ids = [model.index[w] for w in row if w in model.index]
        if not ids:
            continue
        embs = model.embedding[ids]
        weights = (1.0 + model.idf[ids]) ** 2

        if t < n_turns - 1:
            later = np.stack(turn_vecs[t + 1 :])
            # Max positive alignment with any later turn vector
            closure = np.clip((embs @ later.T).max(axis=1), 0.0, 1.0)
        else:
            closure = np.zeros(len(ids))

        open_w = weights * (1.0 - closure)
        closed_w = weights * closure
        open_acc += open_w @ embs
        closed_acc += closed_w @ embs

    o = unit(open_acc)
    c = unit(closed_acc)
    if np.linalg.norm(c) > 1e-8:
        o_perp = o - float(np.dot(o, c)) * c
        return unit(o_perp)
    return o


class OpenClosedModel(BaseModel):
    """Extends ex117a Model with orthogonalized open-vs-closed state."""

    def __init__(self, stories, joint=True):
        super().__init__(stories, joint)
        # Precompute open_ortho keys for every corpus history so we can project
        # from open state without changing the underlying 64-dim basis.
        open_keys = []
        for story in stories:
            vecs = [self.observe(row) for row in story]
            for i in range(1, len(story)):
                win_raw = story[max(0, i - 4) : i]
                win_vecs = vecs[max(0, i - 4) : i]
                open_keys.append(open_closed_state(self, win_raw, win_vecs))
        self.open_keys = np.array(open_keys)

    def project_open(self, state, order):
        scores = self.open_keys @ state
        cutoff = np.partition(scores, -min(32, len(scores)))[-min(32, len(scores))]
        above = np.flatnonzero(scores > cutoff)
        top = np.r_[above, np.flatnonzero(scores == cutoff)[: 32 - len(above)]]
        values = self.values[order[top]]
        return unit(attention(12 * state, self.open_keys[top], values, 0.0)[0])

    def construct_open(self, query, open_vec, draws, prefix, reader, open_weight=1.5):
        row = [START, START]
        for u in draws:
            key = tuple(row[-2:])
            terms, keys, bias, ids = self.banks.get(key, self.banks[key[-1:]])
            logits = keys @ (4 * query) + bias
            if open_weight != 0.0 and open_vec is not None:
                logits = logits + open_weight * (keys @ open_vec)
            if self.bridge:
                logits += 3 * (self.bridge.dest[ids] @ reader(prefix + row[2:]))
            cdf = np.exp(logits - logits.max()).cumsum()
            word = terms[np.searchsorted(cdf / cdf[-1], u, side="right")]
            if word == END:
                break
            row.append(word)
        return row[2:]

    def run_mode(self, raw_turns, turn_vecs, draws, prefix, mode="baseline", open_weight=1.5):
        """Run the 6-step loop under one of four modes:
        - baseline:     exact ex117a continuous 64-token loop
        - open_project: use o_perp for project() and residual feedback
        - open_steer:   keep ex117a project/feedback, add open_weight * (keys @ o_perp) in construct
        - open_full:    use o_perp for project(), feedback, and construct steering
        """
        order = np.arange(len(self.keys))
        o_perp = open_closed_state(self, raw_turns, turn_vecs)

        if mode in ("open_project", "open_full"):
            target = self.project_open(o_perp, order)
            before = o_perp
            # Intended state after appending target: pool turns + target
            # For open-state feedback, measure residual in the same space
            planned = difference(self.context(turn_vecs + [target]), self.context(turn_vecs))
        else:
            target = self.project(self.context(turn_vecs), order)
            before = self.context(turn_vecs)
            planned = difference(self.context(turn_vecs + [target]), before)

        steer_vec = o_perp if mode in ("open_steer", "open_full") else None
        w_open = open_weight if mode in ("open_steer", "open_full") else 0.0

        query = target.copy()
        drafts = []
        ctx_before = self.context(turn_vecs)
        for sample in draws:
            row = self.construct_open(
                query, steer_vec, sample, prefix[-WINDOW:], self.stream.prediction, w_open
            )
            after = self.context(turn_vecs + [self.observe(row)])
            residual = difference(difference(after, ctx_before), planned)
            update, weights = controller(residual)
            drafts.append(Draft(row, float(np.linalg.norm(residual))))
            if weights[0] >= weights[1]:
                break
            query = query - GAIN * update
        return min(drafts, key=lambda d: d.error), drafts


def load_model():
    from itertools import islice

    stream = raw_stories()
    train = [segments(s) for s in islice(stream, TRAIN)]
    return OpenClosedModel(train, joint=True), stream


class OpenClosedChat:
    def __init__(self, model, mode="open_full", open_weight=1.5):
        self.model = model
        self.mode = mode
        self.open_weight = open_weight
        self.raw_history = []
        self.history = []
        self.tokens = []
        self.rng = np.random.default_rng(117)

    def reply(self, text):
        m = self.model
        line = words(text)
        self.tokens = (self.tokens + line)[-WINDOW:]
        self.raw_history.append(line)
        self.raw_history = self.raw_history[-4:]
        self.history.append(m.observe(line))
        self.history = self.history[-4:]
        best, drafts = m.run_mode(
            self.raw_history,
            self.history,
            self.rng.random((BUDGET, SPAN)),
            self.tokens,
            mode=self.mode,
            open_weight=self.open_weight,
        )
        self.tokens = (self.tokens + best.row)[-WINDOW:]
        self.raw_history.append(best.row)
        self.raw_history = self.raw_history[-4:]
        self.history.append(m.observe(best.row))
        self.history = self.history[-4:]
        return best, drafts
