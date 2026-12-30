"""ex121 arms A–F: historical trace vs. event-conditioned prospective retention.

Arms:
  A: Frozen base decoder (no copy/expansion)
  B: ex117h H4 (C_t >= 0.60) + age-only D17 decay (lambda)
  C: B + ex120 additive event reads (2-token occurrence key)
  D: C + ex120 windowed saturation erase
  E: B + learned event-conditioned binding retention rho_theta(b, e_t)
     trained via ordinary next-token prediction on disjoint TinyStories
     (no resolution labels, verb lists, or fixture-specific training),
     with historical trace preserved separately.
  F: E with event representations shuffled across matched fixtures.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

EX117H = Path(__file__).resolve().parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent / "ex117"
for p in (EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import END, START, words
from gated_loop import EPS, GatedModel
from kappa_loop import is_content

ARMS = ("A", "B", "C", "D", "E", "F")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


class EventRetentionLearner:
    """Learns scalar retention rho_theta(b, e_t) = sigmoid(b^T W e_t + bias)
    purely from next-token recurrence prediction on disjoint TinyStories.

    No resolution labels, no verb lists, no fixture-specific training.
    """

    def __init__(self, dim: int, seed: int = 121):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.W = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float64)
        self.bias = 1.0  # start near high retention (~0.73)

    def rho(self, b_vec: np.ndarray, e_vec: np.ndarray) -> float:
        logit = float(b_vec @ self.W @ e_vec + self.bias)
        return float(_sigmoid(np.array([logit]))[0])

    def fit_on_stories(
        self,
        model: GatedModel,
        stories: List[List[List[str]]],
        lr: float = 0.05,
        l2: float = 1e-3,
        max_stories: int = 400,
    ) -> Dict[str, float]:
        """Train rho_theta to predict whether a content word introduced earlier
        in a story recurs in the next segment, given the intervening event
        sentence vector e_t.
        """
        n_pos, n_neg = 0, 0
        losses = []
        for story in stories[:max_stories]:
            if len(story) < 4:
                continue
            for seg_idx in range(len(story) - 2):
                intro = [w for w in story[seg_idx] if w in model.index and is_content(model, w)]
                event = [w for w in story[seg_idx + 1] if w in model.index]
                future = set(w for seg in story[seg_idx + 2 : seg_idx + 4] for w in seg)
                if not intro or not event:
                    continue
                e_vec = _unit(np.mean([model.embedding[model.index[w]] for w in event], axis=0))
                seen = set()
                for w in intro:
                    if w in seen:
                        continue
                    seen.add(w)
                    b_vec = _unit(model.embedding[model.index[w]])
                    y = 1.0 if w in future else 0.0
                    p = self.rho(b_vec, e_vec)
                    loss = -(y * np.log(max(p, 1e-7)) + (1.0 - y) * np.log(max(1.0 - p, 1e-7)))
                    losses.append(float(loss))
                    if y > 0.5:
                        n_pos += 1
                    else:
                        n_neg += 1
                    err = p - y
                    self.W -= lr * (err * np.outer(b_vec, e_vec) + l2 * self.W)
                    self.bias -= lr * err
        return {
            "n_pos": n_pos,
            "n_neg": n_neg,
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "bias": float(self.bias),
            "W_norm": float(np.linalg.norm(self.W)),
        }


class Ex121Processor:
    """Unified processor implementing arms A–F over the frozen ex117h GatedModel."""

    def __init__(
        self,
        model: GatedModel,
        learner: EventRetentionLearner,
        decay_lambda: float = 0.985,
        copy_scale: float = 1.8,
        event_scale: float = 1.2,
    ):
        self.model = model
        self.learner = learner
        self.decay_lambda = decay_lambda
        self.copy_scale = copy_scale
        self.event_scale = event_scale

    def _split_clauses(self, toks: List[str]) -> List[List[str]]:
        clauses: List[List[str]] = []
        cur: List[str] = []
        for w in toks:
            cur.append(w)
            if w in (".", "!", "?"):
                clauses.append(cur)
                cur = []
        if cur:
            clauses.append(cur)
        return clauses

    def compute_prospective_weights(
        self,
        prefix_toks: List[str],
        arm: str,
        shuffled_event_vec: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Return (prospective_weights, historical_weights) for content words in prefix."""
        m = self.model
        clauses = self._split_clauses(prefix_toks)
        prospective: Dict[str, float] = {}
        historical: Dict[str, float] = {}

        for ci, clause in enumerate(clauses):
            valid = [w for w in clause if w in m.index]
            e_vec = (
                _unit(np.mean([m.embedding[m.index[w]] for w in valid], axis=0))
                if valid
                else np.zeros(m.embedding.shape[1])
            )
            # Age decay + event-conditioned retention on existing prospective bindings
            for w in list(prospective.keys()):
                prospective[w] *= self.decay_lambda
                if arm == "E":
                    b_vec = _unit(m.embedding[m.index[w]])
                    prospective[w] *= self.learner.rho(b_vec, e_vec)
                elif arm == "F" and shuffled_event_vec is not None:
                    b_vec = _unit(m.embedding[m.index[w]])
                    prospective[w] *= self.learner.rho(b_vec, shuffled_event_vec)

            # Record newly introduced / mentioned content words
            for w in valid:
                if is_content(m, w):
                    historical[w] = max(historical.get(w, 0.0), 1.0)
                    if w not in prospective:
                        prospective[w] = 1.0
                    elif arm in ("B", "C", "D"):
                        # Age-only / additive arms refresh on mention
                        prospective[w] = min(1.5, prospective[w] + 0.35)

        return prospective, historical

    def _event_read_boosts(
        self,
        prefix_toks: List[str],
        recent_toks: List[str],
        saturation_erase: bool = False,
    ) -> Dict[str, float]:
        """ex120-style 2-token occurrence read with optional windowed saturation erase."""
        if len(recent_toks) < 2 or len(prefix_toks) < 3:
            return {}
        q2 = (recent_toks[-2], recent_toks[-1])
        boosts: Dict[str, float] = {}
        recent_set = set(recent_toks[-16:]) if saturation_erase else set()
        for i in range(len(prefix_toks) - 2):
            if (prefix_toks[i], prefix_toks[i + 1]) == q2:
                nxt = prefix_toks[i + 2]
                if nxt in self.model.index:
                    if saturation_erase and nxt in recent_set:
                        continue
                    boosts[nxt] = boosts.get(nxt, 0.0) + self.event_scale
        return boosts

    def next_token_logprobs(
        self,
        prefix_toks: List[str],
        gen_toks: List[str],
        arm: str,
        shuffled_event_vec: Optional[np.ndarray] = None,
        use_historical: bool = False,
    ) -> Tuple[Tuple[str, ...], np.ndarray, float]:
        """Compute candidate terms, log-probabilities, and gate value for next token."""
        m = self.model
        full_toks = prefix_toks + gen_toks
        row_ctx = [START, START] + full_toks
        key = tuple(row_ctx[-2:])
        used_key = key if key in m.banks else key[-1:]
        terms, keys, bias, ids = m.banks[used_key]

        # Scene query from recent prefix
        query = m.observe(full_toks[-32:])
        sp = m.stream.prediction(full_toks[-64:])
        base_logits = keys @ (4 * query) + bias + 3 * (m.bridge.dest[ids] @ sp)

        if arm == "A":
            lse = float(np.log(np.exp(base_logits - base_logits.max()).sum()) + base_logits.max())
            return terms, base_logits - lse, 0.0

        # Predictive-state permission gate C_t >= 0.60 (strictly before expansion/boost)
        probs = np.exp(base_logits - base_logits.max())
        probs /= probs.sum()
        cmask = m.content_mask(used_key, terms)
        c_t = float(probs[cmask].sum())
        g_t = 1.0 if c_t >= 0.60 else 0.0

        if g_t == 0.0:
            lse = float(np.log(np.exp(base_logits - base_logits.max()).sum()) + base_logits.max())
            return terms, base_logits - lse, 0.0

        prospective, historical = self.compute_prospective_weights(
            full_toks, arm, shuffled_event_vec=shuffled_event_vec
        )
        active_weights = historical if use_historical else prospective

        # Candidate bank expansion for active prefix content words
        term_set = set(terms)
        admit = [
            w for w, wt in sorted(active_weights.items(), key=lambda kv: -kv[1])[:8]
            if w in m.index and w not in term_set
        ]
        cand_terms = terms
        logits = base_logits.copy()
        if admit:
            extra_ids = np.array([m.index[w] for w in admit], dtype=int)
            extra_keys = m.embedding[extra_ids]
            extra_bias = np.array([m.backoff_log_count(used_key, w) for w in admit])
            extra_logits = extra_keys @ (4 * query) + extra_bias + 3 * (m.bridge.dest[extra_ids] @ sp)
            cand_terms = terms + tuple(admit)
            logits = np.concatenate([logits, extra_logits])

        # Apply prospective/historical retention boost
        for idx_t, w in enumerate(cand_terms):
            wt = active_weights.get(w, 0.0)
            if wt > 0.0:
                logits[idx_t] += self.copy_scale * wt

        # Apply ex120 event reads for C and D
        if arm in ("C", "D"):
            ev_boosts = self._event_read_boosts(
                prefix_toks, full_toks, saturation_erase=(arm == "D")
            )
            for idx_t, w in enumerate(cand_terms):
                if w in ev_boosts:
                    logits[idx_t] += ev_boosts[w]

        lse = float(np.log(np.exp(logits - logits.max()).sum()) + logits.max())
        return cand_terms, logits - lse, g_t

    def score_continuation(
        self,
        prefix_str: str,
        cont_str: str,
        arm: str,
        shuffled_event_vec: Optional[np.ndarray] = None,
        use_historical: bool = False,
    ) -> float:
        """Teacher-forced log-probability of cont_str given prefix_str."""
        prefix_toks = words(prefix_str)
        cont_toks = words(cont_str)
        total_lp = 0.0
        gen_toks: List[str] = []
        for w in cont_toks:
            terms, logp, _ = self.next_token_logprobs(
                prefix_toks,
                gen_toks,
                arm,
                shuffled_event_vec=shuffled_event_vec,
                use_historical=use_historical,
            )
            try:
                idx = terms.index(w)
                total_lp += float(logp[idx])
            except ValueError:
                total_lp += -12.0  # OOV/out-of-bank floor
            gen_toks.append(w)
        return total_lp

    def generate(
        self,
        prefix_str: str,
        arm: str,
        draws: np.ndarray,
        shuffled_event_vec: Optional[np.ndarray] = None,
    ) -> List[str]:
        """Generate up to len(draws) tokens using paired uniform draws."""
        prefix_toks = words(prefix_str)
        gen_toks: List[str] = []
        for u in draws:
            terms, logp, _ = self.next_token_logprobs(
                prefix_toks,
                gen_toks,
                arm,
                shuffled_event_vec=shuffled_event_vec,
            )
            probs = np.exp(logp)
            cdf = probs.cumsum()
            w = terms[int(np.searchsorted(cdf / cdf[-1], u, side="right"))]
            if w == END:
                w = "."
            gen_toks.append(w)
        return gen_toks
