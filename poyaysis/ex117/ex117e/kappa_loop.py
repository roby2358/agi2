"""ex117e: Corpus-calculated carryover lift kappa(v|h) + sink-gated ID copy/boost."""

import sys
from collections import Counter, defaultdict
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
    transitions,
    words,
)
from loop import BUDGET, GAIN, controller, difference, raw_stories

CONTENT_IDF_MIN = 2.5
SHRINK = 5.0
BACKOFF_RHO = 0.4


def is_content(model, w):
    return w.isalpha() and w in model.index and model.idf[model.index[w]] >= CONTENT_IDF_MIN


def compute_kappa(model, stories):
    """Step 0: Compute directed, macro-averaged carryover lift kappa_right(v | h)
    for t+1 and t+2, stratified by causal mention history h in {'first', 'active'}
    and controlled for story position (early/mid/late)."""
    # Baseline counts: (w, h, pos_bin) -> [hits_t1, total_t1, hits_t2, total_t2]
    base = defaultdict(lambda: [0, 0, 0, 0])
    # Predicate-object counts: (v, h, w, pos_bin) -> [hits_t1, total_t1, hits_t2, total_t2]
    pred = defaultdict(lambda: [0, 0, 0, 0])

    for story in stories:
        n_seg = len(story)
        if n_seg < 2:
            continue
        seg_sets = [set(row) for row in story]
        seen = set()
        for t in range(n_seg - 1):
            row = story[t]
            pos_bin = min(2, int(3 * t / max(1, n_seg - 1)))
            nxt1 = seg_sets[t + 1]
            has_t2 = t + 2 < n_seg
            nxt2 = seg_sets[t + 2] if has_t2 else ()

            for j, w in enumerate(row):
                if is_content(model, w):
                    h = "active" if w in seen else "first"
                    r1 = 1 if w in nxt1 else 0
                    r2 = 1 if (has_t2 and w in nxt2) else 0
                    b = base[(w, h, pos_bin)]
                    b[0] += r1
                    b[1] += 1
                    if has_t2:
                        b[2] += r2
                        b[3] += 1
                    for d in (1, 2, 3):
                        if j - d >= 0:
                            v = row[j - d]
                            if v in model.index:
                                p = pred[(v, h, w, pos_bin)]
                                p[0] += r1
                                p[1] += 1
                                if has_t2:
                                    p[2] += r2
                                    p[3] += 1
                seen.add(w)

    # Macro-average excess recurrence over (w, pos_bin) for each (v, h)
    acc_t1 = defaultdict(list)
    acc_t2 = defaultdict(list)
    for (v, h, w, pos_bin), (h1, n1, h2, n2) in pred.items():
        bh1, bn1, bh2, bn2 = base[(w, h, pos_bin)]
        if bn1 > 0 and n1 > 0:
            p_base1 = bh1 / bn1
            # Shrunk excess recurrence
            excess1 = ((h1 + SHRINK * p_base1) / (n1 + SHRINK)) - p_base1
            acc_t1[(v, h)].append(excess1)
        if bn2 > 0 and n2 > 0:
            p_base2 = bh2 / bn2
            excess2 = ((h2 + SHRINK * p_base2) / (n2 + SHRINK)) - p_base2
            acc_t2[(v, h)].append(excess2)

    kappa_t1 = {"first": {}, "active": {}}
    kappa_t2 = {"first": {}, "active": {}}
    support = {"first": {}, "active": {}}
    for (v, h), vals in acc_t1.items():
        # Shrink macro-average by number of distinct (w, pos_bin) contexts
        n_ctx = len(vals)
        kappa_t1[h][v] = float(np.sum(vals) / (n_ctx + SHRINK))
        support[h][v] = n_ctx
    for (v, h), vals in acc_t2.items():
        n_ctx = len(vals)
        kappa_t2[h][v] = float(np.sum(vals) / (n_ctx + SHRINK))

    # Calibrate scale of max(0, mean_kappa) on training-only positions
    pos_scores = []
    for story in stories[:1000]:
        seen = set()
        for row in story:
            for j, w in enumerate(row):
                if is_content(model, w):
                    h = "active" if w in seen else "first"
                    vals = [
                        kappa_t1[h].get(row[j - d], 0.0)
                        for d in (1, 2, 3)
                        if j - d >= 0
                    ]
                    if vals:
                        s = max(0.0, float(np.mean(vals)))
                        if s > 0:
                            pos_scores.append(s)
                seen.add(w)
    scale = float(np.std(pos_scores)) if pos_scores else 1.0
    if scale < 1e-8:
        scale = 1.0
    return kappa_t1, kappa_t2, support, scale


def head1_scores(model, tokens, mode="kappa", kappa_map=None, scale=1.0, recency_decay=0.05):
    """Head 1: Open-item finder over content-word positions in tokens[-WINDOW:].

    Modes: 'kappa', 'idf', 'constant' (recency + closure only), 'shuffled'.
    Returns list of (pos, word, id, emb, dest, score) or None.
    """
    win = tokens[-WINDOW:]
    if not win:
        return None
    kept = []
    seen = set()
    for pos, w in enumerate(win):
        if is_content(model, w):
            h = "active" if w in seen else "first"
            kept.append((pos, w, model.index[w], h))
        seen.add(w)
    if not kept:
        return None

    ids = np.asarray([k[2] for k in kept], dtype=int)
    embs = model.embedding[ids]
    dests = model.bridge.dest[ids]
    n = len(kept)

    # Anti-match closure against later content positions
    sim = embs @ embs.T
    closure = np.zeros(n)
    for idx in range(n - 1):
        closure[idx] = np.clip(sim[idx, idx + 1 :].max(), 0.0, 1.0)

    n_win = len(win)
    raw_scores = np.zeros(n)
    for idx, (pos, w, wid, h) in enumerate(kept):
        if mode == "idf":
            base_s = float(model.idf[wid])
        elif mode == "constant":
            base_s = 1.0
        elif mode in ("kappa", "shuffled"):
            vals = [
                kappa_map[h].get(win[pos - d], 0.0)
                for d in (1, 2, 3)
                if pos - d >= 0
            ]
            mean_k = float(np.mean(vals)) if vals else 0.0
            # Safeguard: max(0, mean_k) BEFORE multiplying by (1 - closure)
            base_s = max(0.0, mean_k) / scale
        else:
            raise ValueError(mode)
        age = float(n_win - 1 - pos)
        raw_scores[idx] = base_s * (1.0 - closure[idx]) - recency_decay * age

    m = raw_scores.max()
    log_alpha = raw_scores - m - np.log(np.exp(raw_scores - m).sum())
    return kept, ids, embs, dests, raw_scores, log_alpha


def head2_id_boost(head1_out, stream_pred, temp=6.0, sink=1.0, gamma=3.0):
    """Head 2: Semantic addressing + exact token-ID copy/boost with sink abstention.

    Returns (id_boost_dict, gate_mass) without post-sink renormalization.
    """
    if head1_out is None:
        return {}, 0.0
    kept, ids, _, dests, _, log_alpha = head1_out
    align = dests @ stream_pred
    logits = log_alpha + temp * align

    m = max(float(logits.max()), float(sink))
    w_pos = np.exp(logits - m)
    w_sink = np.exp(sink - m)
    beta = w_pos / (w_pos.sum() + w_sink)
    gate_mass = float(beta.sum())

    boosts = defaultdict(float)
    for idx, (_, w, _, _) in enumerate(kept):
        boosts[w] += gamma * float(beta[idx])
    return dict(boosts), gate_mass


class KappaModel(BaseModel):
    """Extends ex117a Model with kappa_right(v|h), full transition counts, and 2x2 factorial."""

    def __init__(self, stories, joint=True):
        super().__init__(stories, joint)
        rows = [row for story in stories for row in story]
        self.full_counts = transitions(rows)
        self.suffix_totals = {k: c.total() for k, c in self.full_counts.items()}
        self.kappa_t1, self.kappa_t2, self.kappa_support, self.kappa_scale = compute_kappa(
            self, stories
        )
        # Shuffled kappa null for Step 1
        rng = np.random.default_rng(117)
        self.kappa_shuffled = {}
        for h in ("first", "active"):
            keys = list(self.kappa_t1[h].keys())
            vals = list(self.kappa_t1[h].values())
            rng.shuffle(vals)
            self.kappa_shuffled[h] = dict(zip(keys, vals))

    def backoff_log_count(self, key, word):
        """Actual 2-token count if observed (truncated), else rescaled 1-token backoff
        max(0.5, rho * N(a,b) * P(w|b))."""
        c2 = self.full_counts.get(key)
        if c2 is not None and word in c2:
            return float(np.log(c2[word]))
        n_ab = self.suffix_totals.get(key, 0)
        key1 = key[-1:]
        c1 = self.full_counts.get(key1)
        n_b = self.suffix_totals.get(key1, 0)
        p_w_b = (c1[word] / n_b) if (c1 is not None and n_b > 0 and word in c1) else 0.0
        pseudo = max(0.5, BACKOFF_RHO * n_ab * p_w_b)
        return float(np.log(pseudo))

    def construct_factorial(
        self, query, head1_out, draws, prefix, reader, expand=False, boost=False
    ):
        row = [START, START]
        gates = []
        # Top-8 unique open-item words from Head 1 for C/D candidate expansion
        admit_words = []
        if expand and head1_out is not None:
            kept, _, _, _, _, log_alpha = head1_out
            order = np.argsort(log_alpha)[::-1]
            seen_w = set()
            for idx in order:
                w = kept[idx][1]
                if w not in seen_w:
                    seen_w.add(w)
                    admit_words.append(w)
                if len(admit_words) >= 8:
                    break

        for u in draws:
            key = tuple(row[-2:])
            used_key = key if key in self.banks else key[-1:]
            terms, keys, bias, ids = self.banks[used_key]
            sp = reader(prefix + row[2:])

            if expand and admit_words:
                term_set = set(terms)
                extra = [w for w in admit_words if w not in term_set]
                if extra:
                    extra_ids = np.array([self.index[w] for w in extra], dtype=int)
                    extra_keys = self.embedding[extra_ids]
                    extra_bias = np.array(
                        [self.backoff_log_count(used_key, w) for w in extra]
                    )
                    terms = terms + tuple(extra)
                    keys = np.vstack([keys, extra_keys])
                    bias = np.concatenate([bias, extra_bias])
                    ids = np.concatenate([ids, extra_ids])

            logits = keys @ (4 * query) + bias + 3 * (self.bridge.dest[ids] @ sp)

            if boost and head1_out is not None:
                id_boosts, g_mass = head2_id_boost(head1_out, sp)
                gates.append(g_mass)
                for idx_t, w in enumerate(terms):
                    if w in id_boosts:
                        logits[idx_t] += id_boosts[w]

            cdf = np.exp(logits - logits.max()).cumsum()
            word = terms[np.searchsorted(cdf / cdf[-1], u, side="right")]
            if word == END:
                break
            row.append(word)
        return row[2:], (float(np.mean(gates)) if gates else 0.0)

    def run_factorial(self, turns, target, draws, prefix, variant="A"):
        """2x2 Factorial:
        - A: Frozen bank, Boost Off (exact ex117a baseline)
        - B: Frozen bank, Boost On
        - C: Expanded bank, Boost Off
        - D: Expanded bank, Boost On
        """
        expand = variant in ("C", "D")
        boost = variant in ("B", "D")
        h1 = (
            head1_scores(
                self, prefix, mode="kappa", kappa_map=self.kappa_t1, scale=self.kappa_scale
            )
            if (expand or boost)
            else None
        )

        before = self.context(turns)
        planned = difference(self.context(turns + [target]), before)
        query = target.copy()
        drafts = []
        gates = []
        for sample in draws:
            row, g = self.construct_factorial(
                query, h1, sample, prefix[-WINDOW:], self.stream.prediction, expand, boost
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
    return KappaModel(train, joint=True), stream


class KappaChat:
    def __init__(self, model, variant="D"):
        self.model = model
        self.variant = variant
        self.history = []
        self.tokens = []
        self.rng = np.random.default_rng(117)

    def top_open(self, k=3):
        h1 = head1_scores(
            self.model,
            self.tokens,
            mode="kappa",
            kappa_map=self.model.kappa_t1,
            scale=self.model.kappa_scale,
        )
        if h1 is None:
            return []
        kept, _, _, _, _, log_alpha = h1
        alpha = np.exp(log_alpha)
        order = np.argsort(alpha)[::-1][:k]
        return [(kept[i][1], float(alpha[i])) for i in order]

    def reply(self, text):
        m = self.model
        line = words(text)
        self.tokens = (self.tokens + line)[-WINDOW:]
        self.history.append(m.observe(line))
        self.history = self.history[-4:]
        target = m.project(m.context(self.history), np.arange(len(m.keys)))
        best, drafts, gate = m.run_factorial(
            self.history,
            target,
            self.rng.random((BUDGET, SPAN)),
            self.tokens,
            variant=self.variant,
        )
        self.tokens = (self.tokens + best.row)[-WINDOW:]
        self.history.append(m.observe(best.row))
        self.history = self.history[-4:]
        return best, drafts, gate
