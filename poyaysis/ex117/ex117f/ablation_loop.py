"""ex117f: Causal ablation of Head 1 (kappa vs constant vs shuffled vs idf)
and syntactic-compatibility gating on expanded candidates."""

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
from kappa_loop import KappaModel, head1_scores, head2_id_boost
from loop import BUDGET, GAIN, controller, difference, raw_stories

MODES = ("A", "D_kappa", "D_constant", "D_shuffled", "D_idf", "D_kappa_syn")


class AblationModel(KappaModel):
    """Extends ex117e KappaModel with Head-1 causal ablations and 1-token syntactic gating."""

    def construct_ablation(
        self, query, head1_out, draws, prefix, reader, expand=False, boost=False, syn_gate=False
    ):
        row = [START, START]
        gates = []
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
                c1 = self.full_counts.get(used_key[-1:])
                extra = []
                for w in admit_words:
                    if w in term_set:
                        continue
                    if syn_gate and (c1 is None or w not in c1):
                        continue
                    extra.append(w)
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

    def run_ablation(self, turns, target, draws, prefix, mode="A"):
        if mode == "A":
            h1, expand, boost, syn_gate = None, False, False, False
        else:
            expand, boost = True, True
            syn_gate = mode == "D_kappa_syn"
            h1_mode = "kappa" if mode in ("D_kappa", "D_kappa_syn") else mode.split("_")[1]
            kmap = self.kappa_t1 if h1_mode == "kappa" else self.kappa_shuffled
            h1 = head1_scores(
                self, prefix, mode=h1_mode, kappa_map=kmap, scale=self.kappa_scale
            )

        before = self.context(turns)
        planned = difference(self.context(turns + [target]), before)
        query = target.copy()
        drafts = []
        gates = []
        for sample in draws:
            row, g = self.construct_ablation(
                query,
                h1,
                sample,
                prefix[-WINDOW:],
                self.stream.prediction,
                expand=expand,
                boost=boost,
                syn_gate=syn_gate,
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
    return AblationModel(train, joint=True), stream


class AblationChat:
    def __init__(self, model, mode="D_kappa_syn"):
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
        best, drafts, gate = m.run_ablation(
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
