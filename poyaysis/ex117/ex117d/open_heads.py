"""Two-head open-item circuit (Head 1: open-item finder, Head 2: sink-gated reader)
integrated into ex117a's 6-step loop."""

import sys
from itertools import islice
from pathlib import Path

import numpy as np

EX117A = Path(__file__).resolve().parent.parent / "ex117a"
EX117 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EX117A))
sys.path.insert(0, str(EX117))

from bridge import WINDOW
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


def head1_open_items(model, tokens, recency_decay=0.05, temp=1.0):
    """Head 1: Open-item finder (anti-match closure + IDF + recency).

    Returns (ids, embs, dests, log_alpha, words_kept) for known tokens in the
    last WINDOW tokens of the prefix.
    """
    kept = [(w, model.index[w]) for w in tokens[-WINDOW:] if w in model.index]
    if not kept:
        return None
    w_list, ids = zip(*kept)
    ids = np.asarray(ids, dtype=int)
    embs = model.embedding[ids]
    dests = model.bridge.dest[ids]
    idfs = model.idf[ids]
    n = len(ids)

    # Anti-match / closure: max positive cosine with any LATER token in prefix
    sim = embs @ embs.T
    closure = np.zeros(n)
    for j in range(n - 1):
        closure[j] = np.clip(sim[j, j + 1 :].max(), 0.0, 1.0)

    # Openness logit: high IDF * (1 - closure) - recency_decay * distance_from_end
    age = np.arange(n - 1, -1, -1, dtype=float)
    logits = temp * (idfs * (1.0 - closure) - recency_decay * age)
    logits = logits - logits.max()
    log_alpha = logits - np.log(np.exp(logits).sum())
    return ids, embs, dests, log_alpha, w_list


def head2_gated_read(head1_out, stream_pred, temp=6.0, sink=1.0):
    """Head 2: Sink-gated open-item reader (D25).

    Combines Head 1's openness (log_alpha) with slot alignment (dest @ stream_pred),
    competing against a zero-payload sink (sink=None disables the sink).
    Returns (read_vec, gate_mass) where read_vec is NOT unit-normalized so it
    naturally shrinks to 0 when the sink wins.
    """
    if head1_out is None:
        return None, 0.0
    _, embs, dests, log_alpha, _ = head1_out
    align = dests @ stream_pred
    logits = log_alpha + temp * align

    if sink is None:
        m = logits.max()
        w = np.exp(logits - m)
        w = w / w.sum()
        return w @ embs, 1.0

    m = max(float(logits.max()), float(sink))
    w_pos = np.exp(logits - m)
    w_sink = np.exp(sink - m)
    denom = w_pos.sum() + w_sink
    beta = w_pos / denom
    gate_mass = float(beta.sum())
    return beta @ embs, gate_mass


class OpenHeadModel(BaseModel):
    """Extends ex117a Model with the two-head open-item circuit."""

    def construct_open_heads(
        self, query, head1_out, draws, prefix, reader, open_weight=0.0, sink=1.0
    ):
        row = [START, START]
        gates = []
        for u in draws:
            key = tuple(row[-2:])
            terms, keys, bias, ids = self.banks.get(key, self.banks[key[-1:]])
            logits = keys @ (4 * query) + bias
            if self.bridge:
                sp = reader(prefix + row[2:])
                logits = logits + 3 * (self.bridge.dest[ids] @ sp)
                if open_weight != 0.0 and head1_out is not None:
                    r_vec, g_mass = head2_gated_read(head1_out, sp, sink=sink)
                    gates.append(g_mass)
                    if r_vec is not None:
                        logits = logits + open_weight * (keys @ r_vec)
            cdf = np.exp(logits - logits.max()).cumsum()
            word = terms[np.searchsorted(cdf / cdf[-1], u, side="right")]
            if word == END:
                break
            row.append(word)
        mean_gate = float(np.mean(gates)) if gates else 0.0
        return row[2:], mean_gate

    def run_open_heads(self, turns, target, draws, prefix, mode="baseline"):
        """Run the 6-step loop under four modes:
        - baseline:          exact ex117a continuous 64-token loop
        - open_head_ungated: Head 1 + Head 2 without sink (open_weight=2.0)
        - open_head_gated:   Head 1 + Head 2 with sink=1.0 (open_weight=2.0)
        - open_head_sharp:   Head 1 + Head 2 with sink=2.0 (open_weight=3.0)
        """
        before = self.context(turns)
        planned = difference(self.context(turns + [target]), before)
        query = target.copy()

        if mode == "baseline":
            h1, w, sink = None, 0.0, None
        elif mode == "open_head_ungated":
            h1, w, sink = head1_open_items(self, prefix), 2.0, None
        elif mode == "open_head_gated":
            h1, w, sink = head1_open_items(self, prefix), 2.0, 1.0
        elif mode == "open_head_sharp":
            h1, w, sink = head1_open_items(self, prefix), 3.0, 2.0
        else:
            raise ValueError(f"Unknown mode: {mode}")

        drafts = []
        gates = []
        for sample in draws:
            row, g = self.construct_open_heads(
                query, h1, sample, prefix[-WINDOW:], self.stream.prediction, w, sink
            )
            gates.append(g)
            after = self.context(turns + [self.observe(row)])
            residual = difference(difference(after, before), planned)
            update, weights = controller(residual)
            drafts.append(Draft(row, float(np.linalg.norm(residual))))
            if weights[0] >= weights[1]:
                break
            query = query - GAIN * update
        best = min(drafts, key=lambda d: d.error)
        return best, drafts, float(np.mean(gates))


def load_model():
    stream = raw_stories()
    train = [segments(s) for s in islice(stream, TRAIN)]
    return OpenHeadModel(train, joint=True), stream


class OpenHeadChat:
    def __init__(self, model, mode="open_head_gated"):
        self.model = model
        self.mode = mode
        self.history = []
        self.tokens = []
        self.rng = np.random.default_rng(117)

    def top_open(self, k=3):
        h1 = head1_open_items(self.model, self.tokens)
        if h1 is None:
            return []
        _, _, _, log_alpha, w_list = h1
        alpha = np.exp(log_alpha)
        order = np.argsort(alpha)[::-1][:k]
        return [(w_list[i], float(alpha[i])) for i in order]

    def reply(self, text):
        m = self.model
        line = words(text)
        self.tokens = (self.tokens + line)[-WINDOW:]
        self.history.append(m.observe(line))
        self.history = self.history[-4:]
        target = m.project(m.context(self.history), np.arange(len(m.keys)))
        best, drafts, gate = m.run_open_heads(
            self.history,
            target,
            self.rng.random((BUDGET, SPAN)),
            self.tokens,
            mode=self.mode,
        )
        self.tokens = (self.tokens + best.row)[-WINDOW:]
        self.history.append(m.observe(best.row))
        self.history = self.history[-4:]
        return best, drafts, gate
