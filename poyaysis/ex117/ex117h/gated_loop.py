"""ex117h: Predictive-state gating (C_t, C_t^2, C_t^2*(0.5+0.5*R_t), 1[C_t>=0.60])
for candidate-bank expansion and sink-gated exact-ID copy."""

import sys
from itertools import islice
from pathlib import Path

import numpy as np

EX117E = Path(__file__).resolve().parent.parent / "ex117e"
EX117A = Path(__file__).resolve().parent.parent / "ex117a"
EX117 = Path(__file__).resolve().parent.parent
for p in (EX117E, EX117A, EX117):
    sys.path.insert(0, str(p))

from bridge import WINDOW
from dialogue import END, START, SPAN, TRAIN, Draft, render, segments, words
from kappa_loop import KappaModel, head1_scores, head2_id_boost, is_content
from loop import BUDGET, GAIN, controller, difference, raw_stories

MODES = ("A", "D", "H1", "H2", "H3", "H4")
EPS = 1e-4


class GatedModel(KappaModel):
    """Extends ex117e KappaModel with predictive-state retrieval gates H1–H4."""

    def __init__(self, stories, joint=True):
        super().__init__(stories, joint)
        self._content_mask_cache = {}
        self.vocab_size = len(self.index)

    def content_mask(self, used_key, terms):
        m = self._content_mask_cache.get(used_key)
        if m is None:
            m = np.array([is_content(self, w) for w in terms], dtype=bool)
            self._content_mask_cache[used_key] = m
        return m

    def transition_fluency(self, row):
        """Frozen transition table fluency diagnostic:
        returns (overall_logp, func_logp, unseen_2tok_rate)."""
        if not row:
            return 0.0, 0.0, 0.0
        ctx = [START, START]
        all_lp, func_lp = [], []
        unseen = 0
        for w in row:
            key = tuple(ctx[-2:])
            c2 = self.full_counts.get(key)
            n2 = self.suffix_totals.get(key, 0)
            if c2 is not None and w in c2:
                p = (c2[w] + 0.5) / (n2 + 0.5 * self.vocab_size)
            else:
                unseen += 1
                key1 = key[-1:]
                c1 = self.full_counts.get(key1)
                n1 = self.suffix_totals.get(key1, 0)
                cnt1 = c1[w] if (c1 is not None and w in c1) else 0
                p = 0.4 * (cnt1 + 0.5) / (n1 + 0.5 * self.vocab_size)
            lp = float(np.log(max(p, 1e-12)))
            all_lp.append(lp)
            if not is_content(self, w):
                func_lp.append(lp)
            ctx.append(w)
        return (
            float(np.mean(all_lp)),
            float(np.mean(func_lp)) if func_lp else 0.0,
            float(unseen / len(row)),
        )

    def compute_gate(self, mode, c_t, r_t):
        if mode == "D":
            return 1.0
        if mode == "H1":
            return c_t
        if mode == "H2":
            return c_t * c_t
        if mode == "H3":
            return (c_t * c_t) * (0.5 + 0.5 * r_t)
        if mode == "H4":
            return 1.0 if c_t >= 0.60 else 0.0
        return 0.0

    def construct_gated(self, query, head1_out, draws, prefix, reader, mode="A"):
        row = [START, START]
        gates = []
        admit_words = []
        pref_content = set()
        if mode != "A" and head1_out is not None:
            kept, _, _, _, _, log_alpha = head1_out
            pref_content = {w for _, w, _, _ in kept}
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
            base_logits = keys @ (4 * query) + bias + 3 * (self.bridge.dest[ids] @ sp)

            if mode == "A" or head1_out is None:
                logits = base_logits
                cand_terms = terms
            else:
                # Compute C_t and R_t strictly BEFORE expansion and boosting
                probs = np.exp(base_logits - base_logits.max())
                probs /= probs.sum()
                cmask = self.content_mask(used_key, terms)
                c_t = float(probs[cmask].sum())
                if mode == "H3":
                    pmask = np.array([w in pref_content for w in terms], dtype=bool)
                    r_t = float(probs[pmask].sum()) / (c_t + EPS)
                else:
                    r_t = 0.0
                g_t = self.compute_gate(mode, c_t, r_t)
                gates.append(g_t)

                if g_t == 0.0:
                    logits = base_logits
                    cand_terms = terms
                else:
                    cand_terms = terms
                    logits = base_logits.copy()
                    # Candidate expansion (scaled by log(g_t + EPS))
                    term_set = set(terms)
                    extra = [w for w in admit_words if w not in term_set]
                    if extra:
                        extra_ids = np.array([self.index[w] for w in extra], dtype=int)
                        extra_keys = self.embedding[extra_ids]
                        extra_bias = np.array(
                            [self.backoff_log_count(used_key, w) for w in extra]
                        )
                        extra_logits = (
                            extra_keys @ (4 * query)
                            + extra_bias
                            + 3 * (self.bridge.dest[extra_ids] @ sp)
                            + float(np.log(g_t + EPS))
                        )
                        cand_terms = terms + tuple(extra)
                        logits = np.concatenate([logits, extra_logits])

                    # Sink-gated exact-ID copy scaled by g_t
                    id_boosts, _ = head2_id_boost(head1_out, sp)
                    for idx_t, w in enumerate(cand_terms):
                        if w in id_boosts:
                            logits[idx_t] += g_t * id_boosts[w]

            cdf = np.exp(logits - logits.max()).cumsum()
            word = cand_terms[np.searchsorted(cdf / cdf[-1], u, side="right")]
            if word == END:
                break
            row.append(word)
        return row[2:], (float(np.mean(gates)) if gates else 0.0)

    def run_gated(self, turns, target, draws, prefix, mode="A"):
        h1 = (
            head1_scores(
                self, prefix, mode="kappa", kappa_map=self.kappa_t1, scale=self.kappa_scale
            )
            if mode != "A"
            else None
        )
        before = self.context(turns)
        planned = difference(self.context(turns + [target]), before)
        query = target.copy()
        drafts = []
        gates = []
        for sample in draws:
            row, g = self.construct_gated(
                query, h1, sample, prefix[-WINDOW:], self.stream.prediction, mode=mode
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
    return GatedModel(train, joint=True), stream


class GatedChat:
    def __init__(self, model, mode="H2"):
        self.model = model
        self.mode = mode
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
        best, drafts, gate = m.run_gated(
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
