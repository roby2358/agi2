r"""Analytically compiled looped CCG Transformer over frozen BPE tokens.

Compiles `poyaysis/ex04/lexicon.ccg` into deterministic PyTorch weights
(`requires_grad_(False)`). A single shared `CCGBlock` (nearest-active-neighbor
masked attention + fixed linear category projections + ReLU combinator gates)
loops iteratively to execute:
  - Forward Application  (>): X/Y  Y   -> X
  - Backward Application (<): Y    X\Y -> X
  - Forward Composition (>B): X/Y  Y/Z -> X/Z

Handles active & passive voice, nominal/adverbial modifiers, negation,
relative clauses, NP coordination, yes/no questions, and all three open
associative query forms: (t0, rel, ?), (?, rel, t1), and (t0, ?, t1).
Extracted positive declarative triples fold directly into `AssociativeMemoryFFN`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from assoc_db import AssociativeMemoryFFN, FIELD_DIM, decode_id, encode_id
from markov import MarkovFFN
from semantic_emb import DEFAULT_SEMANTIC_DIM, SemanticEmbedding
from ccg_lexicon import (
    ATOM_TO_ID,
    CATEGORY_DIM,
    CCGLexicon,
    DEFAULT_LEXICON,
    DIR_TO_ID,
    NODE_DIM,
    TOKENIZER_PATH,
    Atom,
    Category,
    Slash,
    decode_category,
    encode_category,
    parse_category,
)

# ---------------------------------------------------------------------------
# Residual stream layout
# ---------------------------------------------------------------------------
SL_CAT = slice(0, CATEGORY_DIM)  # 0..98

F_ACTIVE = CATEGORY_DIM + 0
F_PRED = CATEGORY_DIM + 1
F_PASSIVE = CATEGORY_DIM + 2
F_CONVERSE = CATEGORY_DIM + 3
F_NEG = CATEGORY_DIM + 4
F_QUES = CATEGORY_DIM + 5
F_WH_ENT = CATEGORY_DIM + 6
F_WH_REL = CATEGORY_DIM + 7
F_DIRECT = CATEGORY_DIM + 8
F_REL_SUBJ = CATEGORY_DIM + 9
F_REL_OBJ = CATEGORY_DIM + 10
F_BETWEEN = CATEGORY_DIM + 11
F_CONJ = CATEGORY_DIM + 12
F_PUNCT = CATEGORY_DIM + 13
F_SENT_END = CATEGORY_DIM + 14
F_MOD = CATEGORY_DIM + 15
F_AUX = CATEGORY_DIM + 16
F_ARG0_BOUND = CATEGORY_DIM + 17
F_ARG0_WH = CATEGORY_DIM + 18
F_ARG0_ALT_BOUND = CATEGORY_DIM + 19
F_ARG1_BOUND = CATEGORY_DIM + 20
F_ARG1_WH = CATEGORY_DIM + 21
F_ARG1_ALT_BOUND = CATEGORY_DIM + 22
F_REL_BOUND = CATEGORY_DIM + 23
F_COPULA = CATEGORY_DIM + 24
F_TITLE = CATEGORY_DIM + 25

SEM_START = CATEGORY_DIM + 26
SL_TOK = slice(SEM_START, SEM_START + FIELD_DIM)
SL_ARG0 = slice(SEM_START + FIELD_DIM, SEM_START + 2 * FIELD_DIM)
SL_ARG0_ALT = slice(SEM_START + 2 * FIELD_DIM, SEM_START + 3 * FIELD_DIM)
SL_ARG1 = slice(SEM_START + 3 * FIELD_DIM, SEM_START + 4 * FIELD_DIM)
SL_ARG1_ALT = slice(SEM_START + 4 * FIELD_DIM, SEM_START + 5 * FIELD_DIM)
SL_REL = slice(SEM_START + 5 * FIELD_DIM, SEM_START + 6 * FIELD_DIM)

D_MODEL = SEM_START + 6 * FIELD_DIM  # 98 + 26 + 72 = 196

# Category tree node slices (7 nodes x 14 dims)
_N_ROOT = slice(0 * NODE_DIM, 1 * NODE_DIM)
_N_L = slice(1 * NODE_DIM, 2 * NODE_DIM)
_N_R = slice(2 * NODE_DIM, 3 * NODE_DIM)
_N_LL = slice(3 * NODE_DIM, 4 * NODE_DIM)
_N_LR = slice(4 * NODE_DIM, 5 * NODE_DIM)
_N_RL = slice(5 * NODE_DIM, 6 * NODE_DIM)
_N_RR = slice(6 * NODE_DIM, 7 * NODE_DIM)

_DIR_OFFSET = len(ATOM_TO_ID)
_IDX_DIR_NONE = _DIR_OFFSET + DIR_TO_ID["NONE"]
_IDX_DIR_FWD = _DIR_OFFSET + DIR_TO_ID["/"]
_IDX_DIR_BWD = _DIR_OFFSET + DIR_TO_ID["\\"]


class OutOfGrammarError(ValueError):
    """Raised when a prompt does not reduce to a valid CCG clause or query."""


@dataclass(frozen=True)
class ExtractedTriple:
    term0_id: int
    rel_id: int
    term1_id: int
    negated: bool = False
    direct: bool = False


@dataclass(frozen=True)
class QueryResult:
    kind: str  # "yes_no", "subject", "object", "relation"
    answer: Any  # bool for yes_no; list[str] for wh-queries
    answer_ids: list[int]
    triples: list[tuple[str, str, str]]
    semantic_match: bool = False
    similarity: float = 1.0


def _build_pop_matrix() -> Tensor:
    """Linear matrix W_pop (98 x 98) shifting left subtree (result) to root."""
    w = torch.zeros(CATEGORY_DIM, CATEGORY_DIM, dtype=torch.float32)
    eye = torch.eye(NODE_DIM, dtype=torch.float32)
    w[_N_ROOT, _N_L] = eye
    w[_N_L, _N_LL] = eye
    w[_N_R, _N_LR] = eye
    return w


def _build_comp_matrices() -> tuple[Tensor, Tensor]:
    """Linear matrices for Forward Composition (X/Y  Y/Z -> X/Z)."""
    w_left = torch.zeros(CATEGORY_DIM, CATEGORY_DIM, dtype=torch.float32)
    w_right = torch.zeros(CATEGORY_DIM, CATEGORY_DIM, dtype=torch.float32)
    eye = torch.eye(NODE_DIM, dtype=torch.float32)
    # Keep root `/` from left; shift left.L -> L (X), right.R -> R (Z).
    w_left[_N_ROOT, _N_ROOT] = eye
    w_left[_N_L, _N_L] = eye
    w_left[_N_LL, _N_LL] = eye
    w_left[_N_LR, _N_LR] = eye
    w_right[_N_R, _N_R] = eye
    w_right[_N_RL, _N_RL] = eye
    w_right[_N_RR, _N_RR] = eye
    return w_left, w_right


def _exact_vec_eq(a: Tensor, b: Tensor) -> Tensor:
    """Exact piecewise-linear ReLU equality: 1.0 iff a == b on last dim, else 0.0."""
    l1 = (F.relu(a - b) + F.relu(b - a)).sum(dim=-1)
    return F.relu(1.0 - 2.0 * l1)


def _cat_subtree_arg(cat_vecs: Tensor) -> Tensor:
    """Extract the right-child (arg) subtree [R, RL, RR] (42 dims)."""
    return torch.cat((cat_vecs[..., _N_R], cat_vecs[..., _N_RL], cat_vecs[..., _N_RR]), dim=-1)


def _cat_subtree_res(cat_vecs: Tensor) -> Tensor:
    """Extract the left-child (result) subtree [L, LL, LR] (42 dims)."""
    return torch.cat((cat_vecs[..., _N_L], cat_vecs[..., _N_LL], cat_vecs[..., _N_LR]), dim=-1)


def _cat_subtree_root(cat_vecs: Tensor) -> Tensor:
    """Extract the top-2-level subtree [ROOT, L, R] (42 dims)."""
    return torch.cat((cat_vecs[..., _N_ROOT], cat_vecs[..., _N_L], cat_vecs[..., _N_R]), dim=-1)


def _normalize_n_to_np(sub42: Tensor) -> Tensor:
    """Map atomic N -> NP in a 42-dim subtree so N/N, NP/N, and (N\\N) unify with open NPs."""
    out = sub42.clone()
    is_atom_n = out[..., ATOM_TO_ID["N"]] * out[..., _IDX_DIR_NONE]
    out[..., ATOM_TO_ID["N"]] = out[..., ATOM_TO_ID["N"]] - is_atom_n
    out[..., ATOM_TO_ID["NP"]] = out[..., ATOM_TO_ID["NP"]] + is_atom_n
    return out


class CCGBlock(nn.Module):
    """Single looped transformer block executing CCG combinators via attention + ReLU."""

    def __init__(self, attn_sharpness: float = 20.0) -> None:
        super().__init__()
        self.attn_sharpness = attn_sharpness
        self.register_buffer("w_pop", _build_pop_matrix())
        w_cl, w_cr = _build_comp_matrices()
        self.register_buffer("w_comp_left", w_cl)
        self.register_buffer("w_comp_right", w_cr)
        self.register_buffer("cat_np", encode_category(Atom("NP")))
        self.register_buffer("cat_pp", encode_category(Atom("PP")))
        self.register_buffer("cat_s", encode_category(Atom("S")))
        self.register_buffer("cat_s_bwd_np", encode_category(parse_category("S\\NP")))
        self.register_buffer("cat_s_fwd_np", encode_category(parse_category("S/NP")))
        self.register_buffer("cat_trans_pred", encode_category(parse_category("(S\\NP)/NP")))
        self.register_buffer("cat_np_mod", encode_category(parse_category("N\\N")))
        self.requires_grad_(False)

    def _nearest_neighbor_attention(
        self, h: Tensor, sent_ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Attend to nearest active left and nearest active right token in same sentence."""
        T = h.shape[0]
        device = h.device
        idx = torch.arange(T, device=device)
        dist = idx.unsqueeze(0) - idx.unsqueeze(1)  # dist[i, j] = j - i
        same_sent = sent_ids.unsqueeze(0) == sent_ids.unsqueeze(1)
        active_j = h[:, F_ACTIVE].unsqueeze(0) > 0.5

        # Right neighbor: j > i, active_j, same_sent
        right_mask = (dist > 0) & same_sent & active_j
        right_scores = torch.where(
            right_mask,
            -self.attn_sharpness * dist.float(),
            torch.full_like(dist, -1e9, dtype=torch.float32),
        )
        has_right = right_mask.any(dim=1).float()
        right_attn = F.softmax(right_scores, dim=1) * has_right.unsqueeze(1)
        right_h = right_attn @ h
        right_idx = right_attn.argmax(dim=1)

        # Left neighbor: j < i, active_j, same_sent
        left_mask = (dist < 0) & same_sent & active_j
        left_scores = torch.where(
            left_mask,
            self.attn_sharpness * dist.float(),  # dist < 0 so smaller |dist| is higher
            torch.full_like(dist, -1e9, dtype=torch.float32),
        )
        has_left = left_mask.any(dim=1).float()
        left_attn = F.softmax(left_scores, dim=1) * has_left.unsqueeze(1)
        left_h = left_attn @ h
        left_idx = left_attn.argmax(dim=1)

        return left_h, right_h, has_left, has_right, left_idx, right_idx

    @torch.no_grad()
    def forward(
        self, h: Tensor, sent_ids: Tensor, emitted: list[ExtractedTriple]
    ) -> tuple[Tensor, bool]:
        """Execute one deterministic parallel CCG reduction step.

        Returns `(updated_h, changed)`.
        """
        T = h.shape[0]
        h = h.clone()
        left_h, right_h, has_left, has_right, left_idx, right_idx = (
            self._nearest_neighbor_attention(h, sent_ids)
        )

        active = h[:, F_ACTIVE] > 0.5
        cat = h[:, SL_CAT]
        l_cat = left_h[:, SL_CAT]
        r_cat = right_h[:, SL_CAT]

        # Root slash direction indicators (ReLU-exact 0/1)
        is_fwd = cat[:, _IDX_DIR_FWD] > 0.5
        is_bwd = cat[:, _IDX_DIR_BWD] > 0.5
        r_is_fwd = r_cat[:, _IDX_DIR_FWD] > 0.5

        # Exact ReLU subtree unification checks (with N/NP compatibility)
        arg_norm = _normalize_n_to_np(_cat_subtree_arg(cat))
        r_root_norm = _normalize_n_to_np(_cat_subtree_root(r_cat))
        l_root_norm = _normalize_n_to_np(_cat_subtree_root(l_cat))
        r_res_norm = _normalize_n_to_np(_cat_subtree_res(r_cat))

        fwd_match = _exact_vec_eq(arg_norm, r_root_norm) > 0.5
        bwd_match = _exact_vec_eq(arg_norm, l_root_norm) > 0.5
        comp_match = _exact_vec_eq(arg_norm, r_res_norm) > 0.5

        is_np = _exact_vec_eq(cat, self.cat_np.unsqueeze(0)) > 0.5
        l_is_np = _exact_vec_eq(l_cat, self.cat_np.unsqueeze(0)) > 0.5
        r_is_np = _exact_vec_eq(r_cat, self.cat_np.unsqueeze(0)) > 0.5
        is_pp = _exact_vec_eq(cat, self.cat_pp.unsqueeze(0)) > 0.5
        r_is_s_bwd_np = _exact_vec_eq(r_cat, self.cat_s_bwd_np.unsqueeze(0)) > 0.5

        # ------------------------------------------------------------------
        # Step A: Coerce bare title nouns, promote standalone copulas, absorb AUX/NEG/MOD
        # ------------------------------------------------------------------
        # 0a) Bare title nouns (`captain`, `mate`, `sailor`, `harpooneer`) with no right
        #     noun neighbor coerce from `N/N` to `NP` (so "Ahab is the captain." works).
        for i in range(T):
            if not active[i] or h[i, F_TITLE] < 0.5:
                continue
            if _exact_vec_eq(cat[i], self.cat_np) > 0.5:
                continue
            has_right_noun = bool(
                has_right[i] > 0.5
                and (
                    r_is_np[i]
                    or (right_h[i, F_TITLE] > 0.5)
                    or float(_exact_vec_eq(_normalize_n_to_np(_cat_subtree_root(r_cat[i])), _normalize_n_to_np(_cat_subtree_root(self.cat_np))).item()) > 0.5
                )
            )
            if not has_right_noun:
                h[i, SL_CAT] = self.cat_np
                return h, True

        # 0b) Copula promotion: `is`/`Is`/`are`/`was`/`were` becomes `(S\NP)/NP` with
        #     `rel=is` when no other predicate or `between` exists in the sentence.
        for i in range(T):
            if not active[i] or h[i, F_AUX] < 0.5 or h[i, F_COPULA] < 0.5:
                continue
            same_s = (sent_ids == sent_ids[i]) & active
            has_other_pred = bool(
                ((h[:, F_PRED] > 0.5) & same_s).any()
                or ((h[:, F_BETWEEN] > 0.5) & same_s).any()
            )
            if not has_other_pred:
                h[i, SL_CAT] = self.cat_trans_pred
                h[i, F_AUX] = 0.0
                h[i, F_PRED] = 1.0
                h[i, SL_REL] = h[i, SL_TOK]
                h[i, F_REL_BOUND] = 1.0
                return h, True

        # 1) AUX / NEG / MOD attach to their nearest right (or left) active neighbor.
        for i in range(T):
            if not active[i]:
                continue
            is_aux = h[i, F_AUX] > 0.5
            is_neg = (h[i, F_NEG] > 0.5) and (h[i, F_PRED] < 0.5)
            is_mod = h[i, F_MOD] > 0.5
            if not (is_aux or is_neg or is_mod):
                continue
            # Prefer attaching to an active predicate/verb/clause neighbor on the right,
            # else left (handles "always reports", "does not report", "reports directly to").
            target = -1
            if has_right[i] > 0.5:
                rj = int(right_idx[i].item())
                if h[rj, F_PUNCT] < 0.5 and h[rj, F_CONJ] < 0.5:
                    target = rj
            if target == -1 and has_left[i] > 0.5:
                lj = int(left_idx[i].item())
                if h[lj, F_PUNCT] < 0.5:
                    target = lj
            if target != -1:
                if is_neg:
                    h[target, F_NEG] = 1.0
                if is_mod and h[i, F_DIRECT] > 0.5:
                    h[target, F_DIRECT] = 1.0
                if is_aux and h[i, F_QUES] > 0.5:
                    h[target, F_QUES] = 1.0
                h[i, F_ACTIVE] = 0.0
                return h, True

        # 1b) Inverted copula polar question: `Is  NP_1  NP_2 -> S` (e.g. "Is Ahab Captain?")
        for i in range(T):
            if (
                not active[i]
                or h[i, F_COPULA] < 0.5
                or h[i, F_PRED] < 0.5
                or h[i, F_QUES] < 0.5
                or has_left[i] > 0.5
                or has_right[i] < 0.5
            ):
                continue
            rj = int(right_idx[i].item())
            if r_is_np[i] and has_right[rj] > 0.5:
                rrj = int(right_idx[rj].item())
                if is_np[rrj]:
                    h[i, SL_CAT] = self.cat_s
                    self._bind_arg0_from(h, i, rj)
                    self._bind_arg1_from(h, i, rrj)
                    self._merge_features(h, i, rj)
                    self._merge_features(h, i, rrj)
                    h[rj, F_ACTIVE] = 0.0
                    h[rrj, F_ACTIVE] = 0.0
                    return h, True

        # 2) NP Coordination: `NP  and  NP  ->  NP` carrying both entity codes.
        for i in range(T):
            if not active[i] or h[i, F_CONJ] < 0.5:
                continue
            if has_left[i] > 0.5 and has_right[i] > 0.5 and l_is_np[i] and r_is_np[i]:
                lj = int(left_idx[i].item())
                rj = int(right_idx[i].item())
                h[lj, SL_ARG0_ALT] = h[rj, SL_TOK]
                h[lj, F_ARG0_ALT_BOUND] = 1.0
                h[i, F_ACTIVE] = 0.0
                h[rj, F_ACTIVE] = 0.0
                return h, True

        # ------------------------------------------------------------------
        # Step B: Forward Application (>) — X/Y  Y -> X
        # Prefer innermost right-most non-overlapping reduction first.
        # ------------------------------------------------------------------
        want_fwd = active & is_fwd & (has_right > 0.5) & fwd_match
        # Do not let a relative pronoun consume a predicate before the predicate consumes its object.
        for i in range(T - 1, -1, -1):
            if not want_fwd[i]:
                continue
            rj = int(right_idx[i].item())
            if want_fwd[rj]:
                continue
            self._apply_forward(h, i, rj)
            return h, True

        # ------------------------------------------------------------------
        # Step C: Backward Application (<) — Y  X\Y -> X
        # ------------------------------------------------------------------
        want_bwd = active & is_bwd & (has_left > 0.5) & bwd_match
        for i in range(T):
            if not want_bwd[i]:
                continue
            lj = int(left_idx[i].item())
            # Special case: if `lj` is an NP followed by a relative clause `N\N`
            # (or `NP\NP`) that has already captured an embedded clause, emit
            # the relative clause triple while keeping `lj` active for the main clause!
            is_rel_mod = (
                (_exact_vec_eq(cat[i], self.cat_np_mod) > 0.5)
                and (h[i, F_REL_BOUND] > 0.5)
            )
            if is_rel_mod:
                self._apply_relative_clause(h, lj, i, emitted)
                return h, True

            # Normal Backward Application: NP  S\NP -> S
            # If the left NP is preceded by `that` (F_REL_OBJ), wait for object-rel composition below.
            if h[lj, F_WH_ENT] < 0.5 and has_left[lj] > 0.5:
                llj = int(left_idx[lj].item())
                if h[llj, F_REL_OBJ] > 0.5 and h[i, F_ARG1_BOUND] < 0.5:
                    continue

            self._apply_backward(h, lj, i)
            return h, True

        # ------------------------------------------------------------------
        # Step D: Forward Composition (>B) — X/Y  Y/Z -> X/Z
        # Also handles object-relative `NP  (S\NP)/NP -> S/NP` (type-raised >B)
        # and wh-object extraction `Who  S/NP -> S` / `Who  (S\NP)/PP  PP-less`.
        # ------------------------------------------------------------------
        want_comp = active & is_fwd & (has_right > 0.5) & r_is_fwd & comp_match
        for i in range(T):
            if not want_comp[i]:
                continue
            rj = int(right_idx[i].item())
            # Compose X/Y with Y/Z -> X/Z using compiled W_comp_left, W_comp_right
            h[i, SL_CAT] = self.w_comp_left @ h[i, SL_CAT] + self.w_comp_right @ h[rj, SL_CAT]
            self._merge_features(h, i, rj)
            if h[rj, F_PRED] > 0.5 and h[i, F_PRED] < 0.5:
                h[i, F_PRED] = 1.0
                h[i, F_PASSIVE] = h[rj, F_PASSIVE]
                h[i, F_CONVERSE] = h[rj, F_CONVERSE]
                h[i, SL_REL] = h[rj, SL_REL]
                h[i, F_REL_BOUND] = h[rj, F_REL_BOUND]
            h[rj, F_ACTIVE] = 0.0
            return h, True

        # Type-raised composition for object-relative clauses or wh-object questions:
        #   `NP  (S\NP)/NP -> S/NP` or `NP  (S\NP)/PP  PP/NP -> S/NP`
        # (Here `(S\NP)/PP` + `to` (`PP/NP`) already composed into `(S\NP)/NP` via >B above!)
        for i in range(T):
            if not active[i] or not is_np[i] or has_right[i] < 0.5:
                continue
            rj = int(right_idx[i].item())
            r_is_trans_verb = (
                (r_cat[i, _IDX_DIR_FWD] > 0.5)
                and (h[rj, F_PRED] > 0.5)
                and (h[rj, F_ARG0_BOUND] < 0.5)
            )
            if not r_is_trans_verb:
                continue
            # Only fire when left of NP is `that` (F_REL_OBJ) or `Who` (F_WH_ENT)
            if has_left[i] > 0.5:
                llj = int(left_idx[i].item())
                if h[llj, F_REL_OBJ] > 0.5 or h[llj, F_WH_ENT] > 0.5:
                    h[rj, SL_CAT] = self.cat_s_fwd_np
                    self._bind_arg0_from(h, rj, i)
                    self._merge_features(h, rj, i)
                    h[i, F_ACTIVE] = 0.0
                    return h, True

        # Filler-gap Wh-object discharge: `Who  S/NP -> S` (sets arg1_wh = 1)
        for i in range(T):
            if not active[i] or h[i, F_WH_ENT] < 0.5 or has_right[i] < 0.5:
                continue
            rj = int(right_idx[i].item())
            if _exact_vec_eq(h[rj, SL_CAT], self.cat_s_fwd_np) > 0.5:
                h[rj, SL_CAT] = self.cat_s
                h[rj, F_ARG1_WH] = 1.0
                h[rj, F_ARG1_BOUND] = 1.0
                h[rj, F_QUES] = 1.0
                self._merge_features(h, rj, i)
                h[i, F_ACTIVE] = 0.0
                return h, True

        # Subject Wh-discharge: `Who  S\NP -> S` (sets arg0_wh = 1)
        for i in range(T):
            if not active[i] or h[i, F_WH_ENT] < 0.5 or has_right[i] < 0.5:
                continue
            rj = int(right_idx[i].item())
            if r_is_s_bwd_np[i]:
                h[rj, SL_CAT] = self.cat_s
                h[rj, F_ARG0_WH] = 1.0
                h[rj, F_ARG0_BOUND] = 1.0
                h[rj, F_QUES] = 1.0
                self._merge_features(h, rj, i)
                h[i, F_ACTIVE] = 0.0
                return h, True

        # Copular What-query: `What  [is <NP>: S\NP] -> S` (asks `(NP, is, ?)`)
        for i in range(T):
            if not active[i] or h[i, F_WH_REL] < 0.5 or has_right[i] < 0.5:
                continue
            rj = int(right_idx[i].item())
            if r_is_s_bwd_np[i] and h[rj, F_COPULA] > 0.5 and h[rj, F_ARG1_BOUND] > 0.5:
                h[rj, SL_CAT] = self.cat_s
                h[rj, SL_ARG0] = h[rj, SL_ARG1]
                h[rj, F_ARG0_BOUND] = 1.0
                h[rj, F_ARG1_WH] = 1.0
                h[rj, F_ARG1_BOUND] = 1.0
                h[rj, F_QUES] = 1.0
                self._merge_features(h, rj, i)
                h[i, F_ACTIVE] = 0.0
                return h, True

        # Relation Wh-query: `What  [between X and Y: PP] -> S` (sets wh_relation = 1)
        for i in range(T):
            if not active[i] or h[i, F_WH_REL] < 0.5 or has_right[i] < 0.5:
                continue
            rj = int(right_idx[i].item())
            if (_exact_vec_eq(h[rj, SL_CAT], self.cat_pp) > 0.5) and (h[rj, F_BETWEEN] > 0.5):
                h[rj, SL_CAT] = self.cat_s
                h[rj, F_WH_REL] = 1.0
                h[rj, F_QUES] = 1.0
                # Coordinated NP inside `between X and Y` placed X in SL_TOK and Y in SL_ARG0_ALT
                h[rj, SL_ARG0] = h[rj, SL_TOK]
                h[rj, F_ARG0_BOUND] = 1.0
                h[rj, SL_ARG1] = h[rj, SL_ARG0_ALT]
                h[rj, F_ARG1_BOUND] = h[rj, F_ARG0_ALT_BOUND]
                h[rj, F_ARG0_ALT_BOUND] = 0.0
                self._merge_features(h, rj, i)
                h[i, F_ACTIVE] = 0.0
                return h, True

        return h, False

    def _merge_features(self, h: Tensor, dst: int, src: int) -> None:
        for flag in (F_NEG, F_QUES, F_DIRECT, F_BETWEEN):
            if h[src, flag] > 0.5:
                h[dst, flag] = 1.0

    def _bind_arg0_from(self, h: Tensor, dst: int, src: int) -> None:
        h[dst, SL_ARG0] = h[src, SL_TOK]
        h[dst, F_ARG0_BOUND] = 1.0
        if h[src, F_WH_ENT] > 0.5:
            h[dst, F_ARG0_WH] = 1.0
        if h[src, F_ARG0_ALT_BOUND] > 0.5:
            h[dst, SL_ARG0_ALT] = h[src, SL_ARG0_ALT]
            h[dst, F_ARG0_ALT_BOUND] = 1.0

    def _bind_arg1_from(self, h: Tensor, dst: int, src: int) -> None:
        h[dst, SL_ARG1] = h[src, SL_TOK]
        h[dst, F_ARG1_BOUND] = 1.0
        if h[src, F_WH_ENT] > 0.5:
            h[dst, F_ARG1_WH] = 1.0
        if h[src, F_ARG0_ALT_BOUND] > 0.5:
            h[dst, SL_ARG1_ALT] = h[src, SL_ARG0_ALT]
            h[dst, F_ARG1_ALT_BOUND] = 1.0

    def _apply_forward(self, h: Tensor, left: int, right: int) -> None:
        # Pop `/` slash via compiled linear projection W_pop
        new_cat = self.w_pop @ h[left, SL_CAT]
        h[left, SL_CAT] = new_cat
        self._merge_features(h, left, right)

        if h[left, F_PRED] > 0.5:
            # Predicate consuming its complement (PP or NP) -> binds arg1
            self._bind_arg1_from(h, left, right)
        elif h[left, F_REL_SUBJ] > 0.5 or h[left, F_REL_OBJ] > 0.5:
            # Relativizer (`who`/`that`) consuming embedded clause (`S\NP` or `S/NP`)
            h[left, F_PRED] = h[right, F_PRED]
            h[left, F_PASSIVE] = h[right, F_PASSIVE]
            h[left, F_CONVERSE] = h[right, F_CONVERSE]
            h[left, SL_REL] = h[right, SL_REL]
            h[left, F_REL_BOUND] = h[right, F_REL_BOUND]
            h[left, SL_ARG0] = h[right, SL_ARG0]
            h[left, F_ARG0_BOUND] = h[right, F_ARG0_BOUND]
            h[left, SL_ARG0_ALT] = h[right, SL_ARG0_ALT]
            h[left, F_ARG0_ALT_BOUND] = h[right, F_ARG0_ALT_BOUND]
            h[left, SL_ARG1] = h[right, SL_ARG1]
            h[left, F_ARG1_BOUND] = h[right, F_ARG1_BOUND]
            h[left, SL_ARG1_ALT] = h[right, SL_ARG1_ALT]
            h[left, F_ARG1_ALT_BOUND] = h[right, F_ARG1_ALT_BOUND]
        else:
            # Preposition (`PP/NP`) or determiner/adjective (`NP/N`, `N/N`):
            # inherit head entity payload from right child.
            h[left, SL_TOK] = h[right, SL_TOK]
            if h[right, F_ARG0_ALT_BOUND] > 0.5:
                h[left, SL_ARG0_ALT] = h[right, SL_ARG0_ALT]
                h[left, F_ARG0_ALT_BOUND] = 1.0
            if h[right, F_WH_ENT] > 0.5:
                h[left, F_WH_ENT] = 1.0

        h[right, F_ACTIVE] = 0.0

    def _apply_backward(self, h: Tensor, left: int, right: int) -> None:
        # Pop `\` slash via compiled linear projection W_pop
        h[right, SL_CAT] = self.w_pop @ h[right, SL_CAT]
        self._merge_features(h, right, left)
        if h[right, F_PRED] > 0.5:
            self._bind_arg0_from(h, right, left)
        h[left, F_ACTIVE] = 0.0

    def _apply_relative_clause(
        self, h: Tensor, np_idx: int, rel_idx: int, emitted: list[ExtractedTriple]
    ) -> None:
        """Bind host NP into relative clause, emit its triple(s), keep host NP active."""
        rel_h = h[rel_idx].clone()
        if rel_h[F_REL_OBJ] > 0.5:
            # Object relative (`the mate that Ishmael knows`): host NP fills arg1
            rel_h[SL_ARG1] = h[np_idx, SL_TOK]
            rel_h[F_ARG1_BOUND] = 1.0
            if h[np_idx, F_ARG0_ALT_BOUND] > 0.5:
                rel_h[SL_ARG1_ALT] = h[np_idx, SL_ARG0_ALT]
                rel_h[F_ARG1_ALT_BOUND] = 1.0
        else:
            # Subject relative (`Starbuck, who reports to Ahab`): host NP fills arg0
            rel_h[SL_ARG0] = h[np_idx, SL_TOK]
            rel_h[F_ARG0_BOUND] = 1.0
            if h[np_idx, F_ARG0_ALT_BOUND] > 0.5:
                rel_h[SL_ARG0_ALT] = h[np_idx, SL_ARG0_ALT]
                rel_h[F_ARG0_ALT_BOUND] = 1.0

        emitted.extend(_readout_triples_from_state(rel_h))
        # Relative clause is now discharged; host NP remains active for main clause!
        h[rel_idx, F_ACTIVE] = 0.0


def _readout_triples_from_state(state: Tensor) -> list[ExtractedTriple]:
    """Decode `(term0, rel, term1)` triple(s) from a completed clause residual vector.

    Applies passive XOR converse role swap via piecewise-linear ReLU arithmetic
    and expands coordinated NP banks (`ARG0_ALT`, `ARG1_ALT`).
    """
    if state[F_REL_BOUND] < 0.5 or state[F_ARG0_BOUND] < 0.5 or state[F_ARG1_BOUND] < 0.5:
        return []
    if state[F_ARG0_WH] > 0.5 or state[F_ARG1_WH] > 0.5 or state[F_WH_REL] > 0.5:
        return []

    rel_id = decode_id(state[SL_REL])
    arg0_list = [decode_id(state[SL_ARG0])]
    if state[F_ARG0_ALT_BOUND] > 0.5:
        arg0_list.append(decode_id(state[SL_ARG0_ALT]))
    arg1_list = [decode_id(state[SL_ARG1])]
    if state[F_ARG1_ALT_BOUND] > 0.5:
        arg1_list.append(decode_id(state[SL_ARG1_ALT]))

    # ReLU XOR gate for passive voice vs. converse predicate role swap
    p = state[F_PASSIVE]
    c = state[F_CONVERSE]
    swap = float((F.relu(p - c) + F.relu(c - p)).item()) > 0.5
    negated = float(state[F_NEG].item()) > 0.5
    direct = float(state[F_DIRECT].item()) > 0.5

    triples: list[ExtractedTriple] = []
    for a0 in arg0_list:
        for a1 in arg1_list:
            t0, t1 = (a1, a0) if swap else (a0, a1)
            triples.append(
                ExtractedTriple(
                    term0_id=t0,
                    rel_id=rel_id,
                    term1_id=t1,
                    negated=negated,
                    direct=direct,
                )
            )
    return triples


class CCGTransformer(nn.Module):
    """Analytically compiled looped CCG Transformer + FFN associative database."""

    def __init__(
        self,
        lexicon_path: Path | str = DEFAULT_LEXICON,
        tokenizer_path: Path | str = TOKENIZER_PATH,
        max_slots: int = 256,
        max_steps: int = 16,
        compile_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.lexicon = CCGLexicon(lexicon_path=lexicon_path, tokenizer_path=tokenizer_path)
        self.max_steps = int(max_steps)

        # Deterministic compiled embedding table for all 4,096 BPE tokens
        # (or zero-allocated when loading pre-compiled weights from disk).
        if compile_embeddings:
            emb_weight = self._compile_embeddings()
        else:
            emb_weight = torch.zeros(self.lexicon.vocab_size, D_MODEL, dtype=torch.float32)
        self.embedding = nn.Embedding.from_pretrained(emb_weight, freeze=True)
        self.block = CCGBlock()
        self.memory = AssociativeMemoryFFN(max_slots=max_slots)
        self.markov = MarkovFFN(num_transitions=0, max_n=2)
        self.semantic = SemanticEmbedding(
            vocab_size=self.lexicon.vocab_size, dim=DEFAULT_SEMANTIC_DIM
        )
        self.requires_grad_(False)

    def save_weights(self, path: Path | str) -> None:
        """Save compiled transformer weights (CCG, FFN DB, MarkovFFN, SemanticEmbedding)."""
        torch.save(self.state_dict(), Path(path))

    @classmethod
    def from_weights(
        cls,
        path: Path | str,
        lexicon_path: Path | str = DEFAULT_LEXICON,
        tokenizer_path: Path | str = TOKENIZER_PATH,
        max_slots: int = 256,
        max_steps: int = 16,
    ) -> CCGTransformer:
        """Load pre-compiled weights from disk without re-compiling embeddings or Markov."""
        state = torch.load(Path(path), weights_only=True)
        model = cls(
            lexicon_path=lexicon_path,
            tokenizer_path=tokenizer_path,
            max_slots=max_slots,
            max_steps=max_steps,
            compile_embeddings=False,
        )
        if "markov.weights" in state:
            n_trans = int(state["markov.weights"].shape[0])
            max_n = int(state["markov.prefix_ids"].shape[1])
            model.markov = MarkovFFN(num_transitions=n_trans, max_n=max_n)
        if "semantic.embedding.weight" in state:
            v_size, s_dim = state["semantic.embedding.weight"].shape
            model.semantic = SemanticEmbedding(vocab_size=int(v_size), dim=int(s_dim))
        model.load_state_dict(state)
        return model

    def _compile_embeddings(self) -> Tensor:
        """Compile `lexicon.ccg` + open-vocab BPE defaults into a (4096, D_MODEL) tensor."""
        vocab_size = self.lexicon.vocab_size
        table = torch.zeros(vocab_size, D_MODEL, dtype=torch.float32)

        np_vec = encode_category(Atom("NP"))
        for tid in range(vocab_size):
            entry = self.lexicon.lookup_token_id(tid)
            row = table[tid]

            # Category vector
            row[SL_CAT] = np_vec if entry.is_open else encode_category(entry.category)
            row[F_ACTIVE] = 1.0

            # Canonical token / lemma 12-bit bipolar identity
            row[SL_TOK] = encode_id(entry.lemma_id)

            feats = entry.features
            if isinstance(entry.category, Slash) and str(entry.category).startswith("(S\\NP)/"):
                # Declarative / transitive / prepositional predicate
                row[F_PRED] = 1.0
                canon_rel_id, _, is_conv = self.lexicon.resolve_relation(entry.lemma)
                row[SL_REL] = encode_id(canon_rel_id)
                row[F_REL_BOUND] = 1.0
                if feats.get("voice") == "passive":
                    row[F_PASSIVE] = 1.0
                if is_conv:
                    row[F_CONVERSE] = 1.0

            if feats.get("polarity") == "neg":
                row[F_NEG] = 1.0
            if feats.get("force") == "ques":
                row[F_QUES] = 1.0
            if feats.get("wh") == "entity":
                row[F_WH_ENT] = 1.0
            if feats.get("wh") == "relation":
                row[F_WH_REL] = 1.0
            if feats.get("direct") == "true":
                row[F_DIRECT] = 1.0
            if feats.get("rel") == "subj":
                row[F_REL_SUBJ] = 1.0
            if feats.get("rel") == "obj":
                row[F_REL_OBJ] = 1.0
            if feats.get("role") == "between":
                row[F_BETWEEN] = 1.0
            if feats.get("copula") == "true":
                row[F_COPULA] = 1.0
            if feats.get("role") == "title":
                row[F_TITLE] = 1.0
            if entry.category == Atom("CONJ"):
                row[F_CONJ] = 1.0
            if entry.category == Atom("MOD"):
                row[F_MOD] = 1.0
            if entry.category == Atom("AUX"):
                row[F_AUX] = 1.0
            if entry.category == Atom("PUNCT"):
                row[F_PUNCT] = 1.0
                row[F_ACTIVE] = 0.0  # Punctuation does not participate in CCG merges
                if entry.surface in (".", "?", ";"):
                    row[F_SENT_END] = 1.0

        return table

    def _compute_sentence_ids(self, h: Tensor) -> Tensor:
        """Assign monotonic sentence IDs split on `.`, `?`, `;` boundaries."""
        T = h.shape[0]
        sent_ids = torch.zeros(T, dtype=torch.long, device=h.device)
        cur = 0
        for i in range(T):
            sent_ids[i] = cur
            if h[i, F_SENT_END] > 0.5:
                cur += 1
        return sent_ids

    @torch.no_grad()
    def parse_states(self, text: str) -> tuple[Tensor, Tensor, list[ExtractedTriple]]:
        """Run the looped CCGBlock to convergence on `text`.

        Returns `(final_h, sent_ids, emitted_relative_triples)`.
        """
        ids = self.lexicon.tokenize_text(text)
        if not ids:
            raise OutOfGrammarError("Empty input")
        tok_tensor = torch.tensor(ids, dtype=torch.long)
        h = self.embedding(tok_tensor)
        sent_ids = self._compute_sentence_ids(h)
        emitted: list[ExtractedTriple] = []

        # Propagate sentence-level `?` force marker into all tokens of that sentence.
        for s_id in sent_ids.unique().tolist():
            mask = sent_ids == s_id
            if (h[mask, F_QUES] > 0.5).any():
                h[mask, F_QUES] = 1.0

        steps = max(self.max_steps, 2 * h.shape[0])
        for _ in range(steps):
            h, changed = self.block(h, sent_ids, emitted)
            if not changed:
                break

        return h, sent_ids, emitted

    @torch.no_grad()
    def extract_triples(self, text: str) -> list[ExtractedTriple]:
        """Parse declarative passage and return all extracted `(term0, rel, term1)` triples."""
        h, sent_ids, emitted = self.parse_states(text)
        triples: list[ExtractedTriple] = list(emitted)
        for i in range(h.shape[0]):
            if h[i, F_ACTIVE] < 0.5:
                continue
            if _exact_vec_eq(h[i, SL_CAT], self.block.cat_s) > 0.5:
                if h[i, F_QUES] < 0.5:
                    triples.extend(_readout_triples_from_state(h[i]))
        return triples

    @torch.no_grad()
    def read(
        self,
        text: str,
        replace_subject_rel: bool = False,
    ) -> dict[str, Tensor]:
        """Parse declarative sentences, fold positive triples into `self.memory`, return state_dict."""
        triples = self.extract_triples(text)
        for tr in triples:
            if tr.negated:
                continue
            self.memory.write_triple(
                tr.term0_id,
                tr.rel_id,
                tr.term1_id,
                replace_subject_rel=replace_subject_rel,
            )
        return self.memory.state_dict()

    def _semantic_fallback_triples(
        self,
        term0: int | None,
        rel: int | None,
        term1: int | None,
        min_sim: float,
    ) -> tuple[list[tuple[int, int, int]], float]:
        """Rank stored triples by semantic cosine similarity when exact 12-bit lookup misses."""
        if not self.semantic.is_populated:
            return [], 0.0
        stored = self.memory.list_triples()
        if not stored:
            return [], 0.0

        scored: list[tuple[float, tuple[int, int, int]]] = []
        for s0, sr, s1 in stored:
            # Relation must match exactly when specified (avoid confusing `report` with `know`)
            if rel is not None and sr != rel:
                continue
            sims: list[float] = []
            if term0 is not None:
                sims.append(self.semantic.similarity(term0, s0))
            if term1 is not None:
                sims.append(self.semantic.similarity(term1, s1))
            if not sims:
                continue
            score = min(sims)
            if score >= min_sim:
                scored.append((score, (s0, sr, s1)))

        if not scored:
            return [], 0.0
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score = scored[0][0]
        # Keep top matches within a tight band of the best similarity
        best = [tr for sc, tr in scored if sc >= best_score - 1e-4]
        return best, best_score

    @torch.no_grad()
    def ask(
        self,
        question: str,
        semantic_fallback: bool = False,
        min_sim: float = 0.60,
    ) -> QueryResult:
        """Parse a single interrogative sentence and query `self.memory`.

        Exact 12-bit lookup always runs first. When `semantic_fallback=True` and
        exact lookup returns empty/False, falls back to cosine similarity in
        `self.semantic` (compiled PPMI+SVD vectors).
        """
        h, _, _ = self.parse_states(question)
        active_s = [
            i
            for i in range(h.shape[0])
            if h[i, F_ACTIVE] > 0.5
            and float(_exact_vec_eq(h[i, SL_CAT], self.block.cat_s).item()) > 0.5
        ]
        if len(active_s) != 1:
            raise OutOfGrammarError(
                f"Question did not reduce to a single S clause: {question!r}"
            )
        st = h[active_s[0]]
        if st[F_QUES] < 0.5:
            raise OutOfGrammarError(f"Input is not an interrogative question: {question!r}")

        direct = float(st[F_DIRECT].item()) > 0.5

        # 1) Relation Wh-query: `(t0, ?, t1)` — e.g. "What is between Starbuck and Ahab?"
        if st[F_WH_REL] > 0.5 and st[F_ARG0_BOUND] > 0.5 and st[F_ARG1_BOUND] > 0.5:
            t0 = decode_id(st[SL_ARG0])
            t1 = decode_id(st[SL_ARG1])
            rel_ids = self.memory.query_relation(t0, t1)
            if not rel_ids and semantic_fallback:
                fb_triples, best_sim = self._semantic_fallback_triples(t0, None, t1, min_sim)
                if fb_triples:
                    r_ids = [r for _, r, _ in fb_triples]
                    r_names = [self.lexicon.decode_token_id(r) for r in r_ids]
                    triples = [
                        (
                            self.lexicon.decode_token_id(s0),
                            self.lexicon.decode_token_id(sr),
                            self.lexicon.decode_token_id(s1),
                        )
                        for s0, sr, s1 in fb_triples
                    ]
                    return QueryResult(
                        kind="relation",
                        answer=r_names,
                        answer_ids=r_ids,
                        triples=triples,
                        semantic_match=True,
                        similarity=best_sim,
                    )
            rel_names = [self.lexicon.decode_token_id(r) for r in rel_ids]
            t0_s = self.lexicon.decode_token_id(t0)
            t1_s = self.lexicon.decode_token_id(t1)
            triples = [(t0_s, rn, t1_s) for rn in rel_names]
            return QueryResult(
                kind="relation",
                answer=rel_names,
                answer_ids=rel_ids,
                triples=triples,
            )

        if st[F_REL_BOUND] < 0.5 or st[F_ARG0_BOUND] < 0.5 or st[F_ARG1_BOUND] < 0.5:
            raise OutOfGrammarError(f"Incomplete semantic roles in question: {question!r}")

        rel_id = decode_id(st[SL_REL])
        _, rel_axiom, _ = self.lexicon.resolve_relation(rel_id)
        rel_name = self.lexicon.decode_token_id(rel_id)
        transitive = rel_axiom.transitive

        p = st[F_PASSIVE]
        c = st[F_CONVERSE]
        swap = float((F.relu(p - c) + F.relu(c - p)).item()) > 0.5

        a0_wh = float(st[F_ARG0_WH].item()) > 0.5
        a1_wh = float(st[F_ARG1_WH].item()) > 0.5

        # After passive/converse swap, determine which canonical slot is the wh-wildcard.
        if swap:
            subj_wh, obj_wh = a1_wh, a0_wh
            subj_id = decode_id(st[SL_ARG1]) if not subj_wh else -1
            obj_id = decode_id(st[SL_ARG0]) if not obj_wh else -1
        else:
            subj_wh, obj_wh = a0_wh, a1_wh
            subj_id = decode_id(st[SL_ARG0]) if not subj_wh else -1
            obj_id = decode_id(st[SL_ARG1]) if not obj_wh else -1

        # 2) Subject Wh-query: `(?, rel, t1)`
        if subj_wh and not obj_wh:
            ans_ids = self.memory.query_subject(
                rel_id, obj_id, direct_only=direct, transitive=transitive
            )
            if not ans_ids and semantic_fallback:
                fb_triples, best_sim = self._semantic_fallback_triples(None, rel_id, obj_id, min_sim)
                if fb_triples:
                    a_ids = [s0 for s0, _, _ in fb_triples]
                    names = [self.lexicon.decode_token_id(i) for i in a_ids]
                    triples = [
                        (
                            self.lexicon.decode_token_id(s0),
                            rel_name,
                            self.lexicon.decode_token_id(s1),
                        )
                        for s0, _, s1 in fb_triples
                    ]
                    return QueryResult(
                        kind="subject",
                        answer=names,
                        answer_ids=a_ids,
                        triples=triples,
                        semantic_match=True,
                        similarity=best_sim,
                    )
            names = [self.lexicon.decode_token_id(i) for i in ans_ids]
            obj_s = self.lexicon.decode_token_id(obj_id)
            triples = [(n, rel_name, obj_s) for n in names]
            return QueryResult(kind="subject", answer=names, answer_ids=ans_ids, triples=triples)

        # 3) Object Wh-query: `(t0, rel, ?)`
        if obj_wh and not subj_wh:
            ans_ids = self.memory.query_object(
                subj_id, rel_id, direct_only=direct, transitive=transitive
            )
            if not ans_ids and semantic_fallback:
                fb_triples, best_sim = self._semantic_fallback_triples(subj_id, rel_id, None, min_sim)
                if fb_triples:
                    a_ids = [s1 for _, _, s1 in fb_triples]
                    names = [self.lexicon.decode_token_id(i) for i in a_ids]
                    triples = [
                        (
                            self.lexicon.decode_token_id(s0),
                            rel_name,
                            self.lexicon.decode_token_id(s1),
                        )
                        for s0, _, s1 in fb_triples
                    ]
                    return QueryResult(
                        kind="object",
                        answer=names,
                        answer_ids=a_ids,
                        triples=triples,
                        semantic_match=True,
                        similarity=best_sim,
                    )
            names = [self.lexicon.decode_token_id(i) for i in ans_ids]
            subj_s = self.lexicon.decode_token_id(subj_id)
            triples = [(subj_s, rel_name, n) for n in names]
            return QueryResult(kind="object", answer=names, answer_ids=ans_ids, triples=triples)

        # 4) Yes/No verification: `(t0, rel, t1)`
        if not subj_wh and not obj_wh:
            ok = self.memory.verify(
                subj_id, rel_id, obj_id, direct_only=direct, transitive=transitive
            )
            if not ok and semantic_fallback:
                fb_triples, best_sim = self._semantic_fallback_triples(subj_id, rel_id, obj_id, min_sim)
                if fb_triples:
                    s0, sr, s1 = fb_triples[0]
                    return QueryResult(
                        kind="yes_no",
                        answer=True,
                        answer_ids=[s0, sr, s1],
                        triples=[
                            (
                                self.lexicon.decode_token_id(s0),
                                self.lexicon.decode_token_id(sr),
                                self.lexicon.decode_token_id(s1),
                            )
                        ],
                        semantic_match=True,
                        similarity=best_sim,
                    )
            subj_s = self.lexicon.decode_token_id(subj_id)
            obj_s = self.lexicon.decode_token_id(obj_id)
            triples = [(subj_s, rel_name, obj_s)] if ok else []
            return QueryResult(
                kind="yes_no",
                answer=ok,
                answer_ids=[subj_id, rel_id, obj_id] if ok else [],
                triples=triples,
            )

        raise OutOfGrammarError(f"Unsupported wh-question structure: {question!r}")

    def list_triples_readable(self) -> list[tuple[str, str, str]]:
        """Decode all stored triples in `self.memory` into `(term0, rel, term1)` strings."""
        return [
            (
                self.lexicon.decode_token_id(t0),
                self.lexicon.decode_token_id(r),
                self.lexicon.decode_token_id(t1),
            )
            for t0, r, t1 in self.memory.list_triples()
        ]
