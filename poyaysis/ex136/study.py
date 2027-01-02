"""ex136: Zero-gradient DisCoCat low-rank functor contraction + function-word wiring on TinyStories.

Tests whether compiled grammatical contraction (Clark, Coecke, Grefenstette, Pulman, Sadrzadeh
arXiv:1305.0556) produces predictive information beyond constituent words, role order, and the
ex135a per-token Newton residual baseline — with ZERO gradient descent.

Arms (all closed-form Newton ridge on top of frozen ex135a baseline):
  A_base          : Frozen ex135a Newton residual baseline
  B_bag           : e_a + e_v + e_b (64-d) + parse-state indicators
  C_ordered       : PCA64([e_a; e_v; e_b]) + parse-state indicators
  C_ordered_full  : Unrestricted [e_a; e_v; e_b] (192-d) + parse-state indicators
  D_product       : PCA64([e_a * e_v; e_v * e_b]) + parse-state indicators
  E_contract      : Compiled DisCoCat c(a,v,b) = [l*(R_v r); r*(R_v^T l)] (64-d) + parse-state
  F_contract_wire : E_contract + structural function-word wiring (who/that/not/and)
  G_ordered_wire  : C_ordered + identical structural function-word wiring
  H_shuffle       : Frequency-matched permutation of R_v
  I_symmetric     : Symmetrized 0.5*(T_v + T_v^T) in noun space (destroys directionality)
  J_incomplete    : Parse-state & open-slot indicators only
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/work/agi2")
EX135_DIR = ROOT / "poyaysis" / "ex135"
EX135A_DIR = EX135_DIR / "ex135a"
OUT_DIR = ROOT / "poyaysis" / "ex136"
OUT_DIR.mkdir(parents=True, exist_ok=True)

import importlib.util

sys.path.insert(0, str(EX135_DIR))
_spec135 = importlib.util.spec_from_file_location("ex135_study", EX135_DIR / "study.py")
ex135_study = importlib.util.module_from_spec(_spec135)
_spec135.loader.exec_module(ex135_study)

_spec135a = importlib.util.spec_from_file_location("ex135a_study", EX135A_DIR / "study.py")
ex135a = importlib.util.module_from_spec(_spec135a)
_spec135a.loader.exec_module(ex135a)

SEM_DIM = 64
AXIS_DIM = 32
FUNCTOR_RANK = 8
SHRINK_K = 10.0

LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
ALPHAS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

# Function-word sets (matched on lowercased stripped word string)
REL_PRONOUNS = {"who", "that", "which"}
NEG_WORDS = {"not", "never", "no", "didn", "don", "couldn", "wouldn", "wasn", "weren", "isn", "aren", "cant", "won"}
COORD_WORDS = {"and", "but"}
PUNCT_CHARS = set(".!?,;:\n⏎")


def build_semantic_embeddings(raw_emb: np.ndarray, dim: int = SEM_DIM) -> np.ndarray:
    """Construction-only 64-d centered, L2-normalized semantic embeddings from bank.npz."""
    emb = raw_emb.astype(np.float64).copy()
    valid = emb[1:]
    mu = valid.mean(axis=0, keepdims=True)
    centered = valid - mu
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[:dim].T  # (V-1, dim)
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    proj = proj / np.maximum(norms, 1e-8)
    out = np.zeros((len(raw_emb), dim), dtype=np.float32)
    out[1:] = proj.astype(np.float32)
    return out


def classify_tokens(terms: np.ndarray, ccg_probs: np.ndarray):
    """Precompute per-BPE-token word-start flag, punct flag, CCG argmax, and clean lower string."""
    v = len(terms)
    is_start = np.zeros(v, dtype=np.bool_)
    is_punct = np.zeros(v, dtype=np.bool_)
    ccg_cat = np.argmax(ccg_probs, axis=1).astype(np.int32)
    clean_str = [""] * v
    for i in range(v):
        t = str(terms[i])
        if t.startswith("▁"):
            is_start[i] = True
            s = t[1:]
        else:
            s = t
        if t == "⏎" or (len(s) > 0 and all(ch in PUNCT_CHARS for ch in s)):
            is_punct[i] = True
            is_start[i] = True
        clean_str[i] = s.lower()
    return is_start, is_punct, ccg_cat, clean_str


def parse_prefix_causal(
    toks: np.ndarray,
    is_start: np.ndarray,
    is_punct: np.ndarray,
    ccg_cat: np.ndarray,
    clean_str: list[str],
    use_wiring: bool = False,
):
    """Strictly causal word-level incremental parser over a prefix x_{<t}.

    A word is finalized ONLY when a subsequent token in x_{<t} starts a new word or is punct.
    Returns:
      - last completed triple (a_tok, v_tok, b_tok, neg_flag, coord_prev_triple, dist_since_complete)
      - parse_state vector (6-d): [has_triple, has_open_subj, has_open_verb, neg_active, rel_active, recency_decay]
    """
    # Step 1: Extract finalized words (strictly causal: drop trailing unfinalized word)
    words = []  # list of (head_tok, word_str, cat, is_p, end_pos)
    cur_head = -1
    cur_str = ""
    n = len(toks)
    for pos in range(n):
        tid = int(toks[pos])
        if tid == 0:
            continue
        if is_start[tid]:
            if cur_head != -1:
                words.append((cur_head, cur_str, int(ccg_cat[cur_head]), bool(is_punct[cur_head]), pos - 1))
            if is_punct[tid]:
                # Punctuation is immediately finalized as a boundary
                words.append((tid, clean_str[tid], 4, True, pos))
                cur_head = -1
                cur_str = ""
            else:
                cur_head = tid
                cur_str = clean_str[tid]
        else:
            if cur_head != -1:
                cur_str += clean_str[tid]
            else:
                cur_head = tid
                cur_str = clean_str[tid]
    # Note: cur_head at the end is intentionally NOT finalized (strictly causal!)

    # Step 2: Incremental clause state machine
    open_subj = -1
    open_verb = -1
    outer_head = -1
    neg_active = False
    rel_active = False
    coord_active = False

    last_triple = None  # (a, v, b, neg, end_pos)
    prev_triple = None  # for 'and' coordination

    for head_tok, wstr, cat, is_p, end_pos in words:
        if is_p:
            # Clause boundary
            if wstr in {".", "!", "?", "⏎"}:
                open_subj = -1
                open_verb = -1
                outer_head = -1
                neg_active = False
                rel_active = False
                coord_active = False
            continue

        if use_wiring:
            if wstr in NEG_WORDS:
                neg_active = not neg_active
                continue
            if wstr in REL_PRONOUNS:
                # A who V B -> copy A (open_subj or last_triple's b) into relative-clause subject
                if open_subj != -1:
                    outer_head = open_subj
                    rel_active = True
                elif last_triple is not None:
                    outer_head = last_triple[2]
                    open_subj = outer_head
                    rel_active = True
                open_verb = -1
                continue
            if wstr in COORD_WORDS:
                coord_active = True
                # Retain subject for coordinated VP ("Lily ran and jumped")
                open_verb = -1
                continue

        # Autonomous CCG role transitions:
        # cat 0 = Noun/Arg, cat 2 = Transitive Verb/Functor, cat 3 = Intransitive Verb/Adv
        if cat == 0:
            if open_subj == -1:
                open_subj = head_tok
            elif open_verb != -1:
                # Complete (open_subj, open_verb, head_tok) triple!
                if coord_active and last_triple is not None:
                    prev_triple = last_triple
                else:
                    prev_triple = None
                last_triple = (open_subj, open_verb, head_tok, neg_active, end_pos)
                # After completion: if in relative clause, restore outer_head as active subject
                if use_wiring and rel_active and outer_head != -1:
                    open_subj = outer_head
                    rel_active = False
                else:
                    open_subj = head_tok
                open_verb = -1
                neg_active = False
                coord_active = False
            else:
                # Noun followed by noun (or relative object "A that B V"):
                if use_wiring and rel_active and outer_head != -1:
                    # Keep outer_head waiting as missing object, set B as inner subj
                    open_subj = head_tok
                else:
                    open_subj = head_tok
        elif cat == 2:
            if open_subj != -1:
                open_verb = head_tok
                # If "A that B V" (rel_active with outer_head != open_subj), complete immediately with outer_head as obj!
                if use_wiring and rel_active and outer_head != -1 and outer_head != open_subj:
                    if coord_active and last_triple is not None:
                        prev_triple = last_triple
                    else:
                        prev_triple = None
                    last_triple = (open_subj, open_verb, outer_head, neg_active, end_pos)
                    open_subj = outer_head
                    open_verb = -1
                    rel_active = False
                    neg_active = False
                    coord_active = False

    has_triple = 1.0 if last_triple is not None else 0.0
    dist = (n - 1 - last_triple[4]) if last_triple is not None else 999
    recency = math.exp(-dist / 8.0) if last_triple is not None else 0.0
    parse_state = np.array([
        has_triple,
        1.0 if open_subj != -1 else 0.0,
        1.0 if open_verb != -1 else 0.0,
        1.0 if neg_active else 0.0,
        1.0 if rel_active else 0.0,
        recency,
    ], dtype=np.float32)

    return last_triple, prev_triple, dist, parse_state


def extract_construction_triples(
    compile_stories: list[str],
    tokenizer,
    is_start: np.ndarray,
    is_punct: np.ndarray,
    ccg_cat: np.ndarray,
    clean_str: list[str],
):
    """Extract all (a, v, b) triples from the 2,000 construction stories."""
    triples = []
    for story in compile_stories:
        ids = tokenizer.encode_text(story)
        # Walk through finalized words of the full story
        words = []
        cur_head = -1
        cur_str = ""
        for tid in ids:
            if tid == 0:
                continue
            if is_start[tid]:
                if cur_head != -1:
                    words.append((cur_head, cur_str, int(ccg_cat[cur_head]), bool(is_punct[cur_head])))
                if is_punct[tid]:
                    words.append((tid, clean_str[tid], 4, True))
                    cur_head = -1
                    cur_str = ""
                else:
                    cur_head = tid
                    cur_str = clean_str[tid]
            else:
                if cur_head != -1:
                    cur_str += clean_str[tid]
                else:
                    cur_head = tid
                    cur_str = clean_str[tid]
        if cur_head != -1:
            words.append((cur_head, cur_str, int(ccg_cat[cur_head]), bool(is_punct[cur_head])))

        open_subj = -1
        open_verb = -1
        for head_tok, wstr, cat, is_p in words:
            if is_p:
                if wstr in {".", "!", "?", "⏎"}:
                    open_subj = -1
                    open_verb = -1
                continue
            if cat == 0:
                if open_subj == -1:
                    open_subj = head_tok
                elif open_verb != -1:
                    triples.append((open_subj, open_verb, head_tok))
                    open_subj = head_tok
                    open_verb = -1
                else:
                    open_subj = head_tok
            elif cat == 2:
                if open_subj != -1:
                    open_verb = head_tok
    return triples


def compile_discocat_operators(triples: list[tuple[int, int, int]], sem_emb: np.ndarray, seed: int = 136):
    """Compile low-rank directional functor operators R_v, U, V from construction triples."""
    d = sem_emb.shape[1]
    by_v = defaultdict(list)
    seen_triples = set()
    seen_pairs = set()
    seen_av = set()
    seen_vb = set()
    for a, v, b in triples:
        by_v[v].append((a, b))
        seen_triples.add((a, v, b))
        seen_pairs.add((a, b))
        seen_av.add((a, v))
        seen_vb.add((v, b))

    # Global argument-pair expectation T_global
    T_global = np.zeros((d, d), dtype=np.float64)
    total_n = len(triples)
    a_all = np.array([t[0] for t in triples], dtype=np.int32)
    b_all = np.array([t[2] for t in triples], dtype=np.int32)
    ea_all = sem_emb[a_all].astype(np.float64)
    eb_all = sem_emb[b_all].astype(np.float64)
    T_global = (ea_all.T @ eb_all) / max(total_n, 1)

    # Per-functor shrunk directional operators T_hat_v
    T_hat = {}
    counts = {}
    M_left = np.zeros((d, d), dtype=np.float64)
    M_right = np.zeros((d, d), dtype=np.float64)

    for v, pairs in by_v.items():
        nv = len(pairs)
        counts[v] = nv
        pa = np.array([p[0] for p in pairs], dtype=np.int32)
        pb = np.array([p[1] for p in pairs], dtype=np.int32)
        Tv = (sem_emb[pa].astype(np.float64).T @ sem_emb[pb].astype(np.float64)) / float(nv)
        shrink = nv / (nv + SHRINK_K)
        Th = shrink * (Tv - T_global)
        T_hat[v] = Th
        M_left += nv * (Th @ Th.T)
        M_right += nv * (Th.T @ Th)

    # Shared left and right grammatical axes U, V (d x AXIS_DIM)
    eigvals_l, eigvecs_l = np.linalg.eigh(M_left)
    U = eigvecs_l[:, -AXIS_DIM:][:, ::-1].astype(np.float32)
    eigvals_r, eigvecs_r = np.linalg.eigh(M_right)
    V = eigvecs_r[:, -AXIS_DIM:][:, ::-1].astype(np.float32)

    # Rank-8 truncated R_v = U^T T_hat_v V, plus symmetric control and frequency-matched shuffle
    R_v = {}
    R_sym = {}
    for v, Th in T_hat.items():
        Rv = U.T @ Th.astype(np.float32) @ V
        u_r, s_r, vt_r = np.linalg.svd(Rv, full_matrices=False)
        k = min(FUNCTOR_RANK, len(s_r))
        R_v[v] = (u_r[:, :k] * s_r[:k]) @ vt_r[:k, :]

        # Symmetrized in original noun space
        Th_sym = 0.5 * (Th + Th.T)
        Rs = U.T @ Th_sym.astype(np.float32) @ V
        u_s, s_s, vt_s = np.linalg.svd(Rs, full_matrices=False)
        R_sym[v] = (u_s[:, :k] * s_s[:k]) @ vt_s[:k, :]

    # Frequency-matched permutation of R_v (bucket by log2(count))
    rng = np.random.RandomState(seed)
    buckets = defaultdict(list)
    for v, nv in counts.items():
        b_id = int(math.log2(max(nv, 1)))
        buckets[b_id].append(v)
    R_shuf = {}
    for b_id, vs in buckets.items():
        perm = list(vs)
        if len(perm) > 1:
            rng.shuffle(perm)
        for orig_v, perm_v in zip(vs, perm):
            R_shuf[orig_v] = R_v[perm_v]

    # Also compute construction PCA64 for C_ordered (192->64) and D_product (128->64)
    ev_all = sem_emb[np.array([t[1] for t in triples], dtype=np.int32)].astype(np.float64)
    ord_mat = np.concatenate([ea_all, ev_all, eb_all], axis=1)  # (N, 192)
    ord_mu = ord_mat.mean(axis=0, keepdims=True)
    _, _, vt_ord = np.linalg.svd(ord_mat - ord_mu, full_matrices=False)
    P_ord = vt_ord[:SEM_DIM].T.astype(np.float32)  # (192, 64)

    prod_mat = np.concatenate([ea_all * ev_all, ev_all * eb_all], axis=1)  # (N, 128)
    prod_mu = prod_mat.mean(axis=0, keepdims=True)
    _, _, vt_prod = np.linalg.svd(prod_mat - prod_mu, full_matrices=False)
    P_prod = vt_prod[:SEM_DIM].T.astype(np.float32)  # (128, 64)

    return {
        "U": U,
        "V": V,
        "R_v": R_v,
        "R_sym": R_sym,
        "R_shuf": R_shuf,
        "counts": counts,
        "seen_triples": seen_triples,
        "seen_pairs": seen_pairs,
        "seen_av": seen_av,
        "seen_vb": seen_vb,
        "ord_mu": ord_mu.astype(np.float32),
        "P_ord": P_ord,
        "prod_mu": prod_mu.astype(np.float32),
        "P_prod": P_prod,
    }


def contract_triple(a: int, v: int, b: int, sem_emb: np.ndarray, U: np.ndarray, V: np.ndarray, R_map: dict) -> np.ndarray:
    """Compute c(a,v,b) = [l * (R_v r); r * (R_v^T l)] in R^64."""
    Rv = R_map.get(v)
    if Rv is None:
        return np.zeros(SEM_DIM, dtype=np.float32)
    l = sem_emb[a] @ U  # (32,)
    r = sem_emb[b] @ V  # (32,)
    c1 = l * (Rv @ r)
    c2 = r * (Rv.T @ l)
    return np.concatenate([c1, c2], axis=0)


def extract_split_features(
    prefixes: np.ndarray,
    sem_emb: np.ndarray,
    ops: dict,
    tok_meta: tuple,
):
    """Extract all arm feature matrices for a split (strictly causal)."""
    is_start, is_punct, ccg_cat, clean_str = tok_meta
    U, V = ops["U"], ops["V"]
    R_v, R_sym, R_shuf = ops["R_v"], ops["R_sym"], ops["R_shuf"]
    ord_mu, P_ord = ops["ord_mu"][0], ops["P_ord"]
    prod_mu, P_prod = ops["prod_mu"][0], ops["P_prod"]

    n = len(prefixes)
    f_bag = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_ord = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_ord_full = np.zeros((n, SEM_DIM * 3 + 6), dtype=np.float32)
    f_prod = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_con = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_con_w = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_ord_w = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_shuf = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_sym = np.zeros((n, SEM_DIM + 6), dtype=np.float32)
    f_inc = np.zeros((n, 6), dtype=np.float32)

    dists = np.full(n, 999, dtype=np.int32)
    strata = np.full(n, -1, dtype=np.int32)  # 0=seen_triple, 1=unseen_pair_known_v, 2=unseen_av_or_vb, 3=unseen_v

    for i in range(n):
        pref = prefixes[i]
        # Unwired parse
        t0, _, d0, ps0 = parse_prefix_causal(pref, is_start, is_punct, ccg_cat, clean_str, use_wiring=False)
        f_inc[i] = ps0
        dists[i] = d0
        if t0 is not None:
            a, v, b, neg, _ = t0
            ea, ev, eb = sem_emb[a], sem_emb[v], sem_emb[b]
            bag = ea + ev + eb
            ord_raw = np.concatenate([ea, ev, eb], axis=0)
            ord64 = (ord_raw - ord_mu) @ P_ord
            prod_raw = np.concatenate([ea * ev, ev * eb], axis=0)
            prod64 = (prod_raw - prod_mu) @ P_prod
            con = contract_triple(a, v, b, sem_emb, U, V, R_v)
            shuf = contract_triple(a, v, b, sem_emb, U, V, R_shuf)
            sym = contract_triple(a, v, b, sem_emb, U, V, R_sym)

            f_bag[i, :SEM_DIM] = bag
            f_ord[i, :SEM_DIM] = ord64
            f_ord_full[i, :SEM_DIM * 3] = ord_raw
            f_prod[i, :SEM_DIM] = prod64
            f_con[i, :SEM_DIM] = con
            f_shuf[i, :SEM_DIM] = shuf
            f_sym[i, :SEM_DIM] = sym

            # Stratify exposure
            if (a, v, b) in ops["seen_triples"]:
                strata[i] = 0
            elif v in R_v:
                if (a, v) in ops["seen_av"] and (v, b) in ops["seen_vb"]:
                    strata[i] = 1
                else:
                    strata[i] = 2
            else:
                strata[i] = 3

        f_bag[i, SEM_DIM:] = ps0
        f_ord[i, SEM_DIM:] = ps0
        f_ord_full[i, SEM_DIM * 3:] = ps0
        f_prod[i, SEM_DIM:] = ps0
        f_con[i, SEM_DIM:] = ps0
        f_shuf[i, SEM_DIM:] = ps0
        f_sym[i, SEM_DIM:] = ps0

        # Wired parse (who/that/not/and)
        tw, prev_tw, _, psw = parse_prefix_causal(pref, is_start, is_punct, ccg_cat, clean_str, use_wiring=True)
        if tw is not None:
            a, v, b, neg, _ = tw
            sign = -1.0 if neg else 1.0
            con_w = sign * contract_triple(a, v, b, sem_emb, U, V, R_v)
            ord_raw_w = np.concatenate([sem_emb[a], sem_emb[v], sem_emb[b]], axis=0)
            ord_w = sign * ((ord_raw_w - ord_mu) @ P_ord)
            if prev_tw is not None:
                pa, pv, pb, pneg, _ = prev_tw
                psign = -1.0 if pneg else 1.0
                con_w = 0.5 * (con_w + psign * contract_triple(pa, pv, pb, sem_emb, U, V, R_v))
                pord_raw = np.concatenate([sem_emb[pa], sem_emb[pv], sem_emb[pb]], axis=0)
                ord_w = 0.5 * (ord_w + psign * ((pord_raw - ord_mu) @ P_ord))
            f_con_w[i, :SEM_DIM] = con_w
            f_ord_w[i, :SEM_DIM] = ord_w
        f_con_w[i, SEM_DIM:] = psw
        f_ord_w[i, SEM_DIM:] = psw

    return {
        "B_bag": f_bag,
        "C_ordered": f_ord,
        "C_ordered_full": f_ord_full,
        "D_product": f_prod,
        "E_contract": f_con,
        "F_contract_wire": f_con_w,
        "G_ordered_wire": f_ord_w,
        "H_shuffle": f_shuf,
        "I_symmetric": f_sym,
        "J_incomplete": f_inc,
    }, dists, strata


@torch.no_grad()
def fit_newton_ridge(
    x_tr: np.ndarray,
    x_dv: np.ndarray,
    x_ev: np.ndarray,
    tr_lp: torch.Tensor,
    tr_tgt: torch.Tensor,
    dv_lp: torch.Tensor,
    dv_tgt: torch.Tensor,
    ev_lp: torch.Tensor,
    ev_tgt: torch.Tensor,
    device: torch.device,
):
    """Standardize features, fit closed-form Newton ridge on tr, tune (lambda, alpha) on dv, eval on ev."""
    xt, xd, xe = ex135a.standardize_with_intercept(x_tr, x_dv, x_ev)
    xt_t = torch.from_numpy(xt).to(device)
    xd_t = torch.from_numpy(xd).to(device)
    xe_t = torch.from_numpy(xe).to(device)

    G, C, _ = ex135a.compute_cross_cov(xt_t, tr_tgt, tr_lp, mode="newton")
    d = C.shape[0]
    eye = torch.eye(d, dtype=torch.float64, device=device)

    best_dv = 1e9
    best_cfg = None
    best_W = None
    for lam in LAMBDAS:
        W = torch.linalg.solve(C + lam * eye, G.T).T.float()  # (V, D)
        W[0] = 0.0
        # Precompute dv logits delta once per lambda
        dv_delta = xd_t @ W.T  # (N_dv, V)
        for alpha in ALPHAS:
            logits = dv_lp.float() + alpha * dv_delta
            logits[:, 0] = -1e9
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp[torch.arange(len(dv_tgt), device=device), dv_tgt]
            bits = float(nll.mean().item() / math.log(2.0))
            if bits < best_dv:
                best_dv = bits
                best_cfg = (lam, alpha)
                best_W = W

    lam, alpha = best_cfg
    # Evaluate on ev (return per-token nll in bits for window/stratum slicing)
    ev_bits = np.empty(len(ev_tgt), dtype=np.float32)
    top1 = 0
    top32 = 0
    for s in range(0, len(ev_tgt), 4096):
        e = min(len(ev_tgt), s + 4096)
        logits = ev_lp[s:e].float() + alpha * (xe_t[s:e] @ best_W.T)
        logits[:, 0] = -1e9
        lp = F.log_softmax(logits, dim=-1)
        tgt = ev_tgt[s:e]
        nll = -lp[torch.arange(e - s, device=device), tgt]
        ev_bits[s:e] = (nll / math.log(2.0)).cpu().numpy()
        top1 += int((logits.argmax(dim=-1) == tgt).sum().item())
        top32 += int((torch.topk(logits, 32, dim=-1).indices == tgt.unsqueeze(1)).any(dim=1).sum().item())

    return {
        "lam": lam,
        "alpha": alpha,
        "dev_bits": best_dv,
        "ev_bits_arr": ev_bits,
        "bits": float(ev_bits.mean()),
        "top1": top1 / len(ev_tgt),
        "top32": top32 / len(ev_tgt),
        "W": best_W,
        "mu": x_tr.mean(axis=0, keepdims=True),
        "sd": np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6),
    }


@torch.no_grad()
def build_oof_ex135a_baseline(cache, e_norm: np.ndarray, device: torch.device):
    """Build strictly out-of-fit ex135a Newton residual log_probs on tr (2-fold), and full-tr fit on dv/ev."""
    u_tr, q_tr, l_tr = ex135a.build_features(cache["tr"], e_norm)
    u_dv, q_dv, l_dv = ex135a.build_features(cache["dv"], e_norm)
    u_ev, q_ev, l_ev = ex135a.build_features(cache["ev"], e_norm)

    x_tr = np.concatenate([u_tr, q_tr, l_tr], axis=1)
    x_dv = np.concatenate([u_dv, q_dv, l_dv], axis=1)
    x_ev = np.concatenate([u_ev, q_ev, l_ev], axis=1)

    tr_lp_raw = torch.from_numpy(cache["tr"]["log_probs"]).to(device)
    tr_tgt = torch.from_numpy(cache["tr"]["targets"].astype(np.int64)).to(device)
    dv_lp_raw = torch.from_numpy(cache["dv"]["log_probs"]).to(device)
    dv_tgt = torch.from_numpy(cache["dv"]["targets"].astype(np.int64)).to(device)
    ev_lp_raw = torch.from_numpy(cache["ev"]["log_probs"]).to(device)
    ev_tgt = torch.from_numpy(cache["ev"]["targets"].astype(np.int64)).to(device)

    # Full-tr fit for dv and ev
    full = fit_newton_ridge(x_tr, x_dv, x_ev, tr_lp_raw, tr_tgt, dv_lp_raw, dv_tgt, ev_lp_raw, ev_tgt, device)
    lam_b, alpha_b, W_b = full["lam"], full["alpha"], full["W"]

    def _apply_lp(x_np, lp_raw, W, mu, sd, alpha):
        z = (x_np - mu) / sd
        z = np.concatenate([z, np.ones((len(z), 1), dtype=np.float32)], axis=1)
        out = torch.empty_like(lp_raw, dtype=torch.float16)
        for s in range(0, len(z), 4096):
            e = min(len(z), s + 4096)
            xb = torch.from_numpy(z[s:e]).to(device)
            logits = lp_raw[s:e].float() + alpha * (xb @ W.T)
            logits[:, 0] = -1e9
            out[s:e] = F.log_softmax(logits, dim=-1).half()
        return out

    dv_lp_base = _apply_lp(x_dv, dv_lp_raw, W_b, full["mu"], full["sd"], alpha_b)
    ev_lp_base = _apply_lp(x_ev, ev_lp_raw, W_b, full["mu"], full["sd"], alpha_b)

    # 2-fold out-of-fit on tr (contiguous halves approximate story-level split cleanly)
    mid = len(x_tr) // 2
    tr_lp_base = torch.empty_like(tr_lp_raw, dtype=torch.float16)
    eye = torch.eye(x_tr.shape[1] + 1, dtype=torch.float64, device=device)
    for (s_fit, e_fit), (s_oof, e_oof) in [((0, mid), (mid, len(x_tr))), ((mid, len(x_tr)), (0, mid))]:
        xf = x_tr[s_fit:e_fit]
        mu_f = xf.mean(axis=0, keepdims=True)
        sd_f = np.maximum(xf.std(axis=0, keepdims=True), 1e-6)
        zf = np.concatenate([(xf - mu_f) / sd_f, np.ones((len(xf), 1), dtype=np.float32)], axis=1)
        zf_t = torch.from_numpy(zf).to(device)
        Gf, Cf, _ = ex135a.compute_cross_cov(zf_t, tr_tgt[s_fit:e_fit], tr_lp_raw[s_fit:e_fit], mode="newton")
        Wf = torch.linalg.solve(Cf + lam_b * eye, Gf.T).T.float()
        Wf[0] = 0.0
        tr_lp_base[s_oof:e_oof] = _apply_lp(x_tr[s_oof:e_oof], tr_lp_raw[s_oof:e_oof], Wf, mu_f, sd_f, alpha_b)

    return full, tr_lp_base, dv_lp_base, ev_lp_base, tr_tgt, dv_tgt, ev_tgt


def run_role_order_probes(ops: dict, sem_emb: np.ndarray, terms: np.ndarray):
    """Probe 1 (Argument Reversal) and Probe 2 (Functor Substitution) on compiled DisCoCat geometry."""
    term_to_id = {str(t): i for i, t in enumerate(terms)}
    U, V, R_v, R_sym = ops["U"], ops["V"], ops["R_v"], ops["R_sym"]

    def _tid(word: str):
        return term_to_id.get("▁" + word, term_to_id.get(word, -1))

    # Find frequent (a, v, b) pairs in R_v for clean role-reversal probes
    probe_pairs = [
        ("Lily", "helped", "Ben"),
        ("Tom", "pushed", "Lily"),
        ("Bob", "gave", "Jane"),
        ("dog", "chased", "cat"),
        ("boy", "found", "ball"),
        ("mom", "hugged", "girl"),
        ("cat", "saw", "bird"),
        ("dad", "told", "boy"),
    ]
    rev_cos_dir = []
    rev_cos_sym = []
    rev_details = []
    for a_w, v_w, b_w in probe_pairs:
        a, v, b = _tid(a_w), _tid(v_w), _tid(b_w)
        if a > 0 and b > 0 and v in R_v:
            c_ab = contract_triple(a, v, b, sem_emb, U, V, R_v)
            c_ba = contract_triple(b, v, a, sem_emb, U, V, R_v)
            n1, n2 = np.linalg.norm(c_ab), np.linalg.norm(c_ba)
            if n1 > 1e-8 and n2 > 1e-8:
                cos_d = float(np.dot(c_ab, c_ba) / (n1 * n2))
                rev_cos_dir.append(cos_d)

                s_ab = contract_triple(a, v, b, sem_emb, U, V, R_sym)
                s_ba = contract_triple(b, v, a, sem_emb, U, V, R_sym)
                cos_s = float(np.dot(s_ab, s_ba) / (max(np.linalg.norm(s_ab) * np.linalg.norm(s_ba), 1e-8)))
                rev_cos_sym.append(cos_s)
                rev_details.append({"triple": f"{a_w} {v_w} {b_w}", "cos_dir": round(cos_d, 4), "cos_sym": round(cos_s, 4)})

    # Probe 2: Functor substitution on fixed participants (Lily, Ben) / (boy, dog)
    sub_cos = []
    verbs = [w for w in ["helped", "hugged", "saw", "told", "gave", "found", "chased", "pushed"] if _tid(w) in R_v]
    a, b = _tid("boy"), _tid("dog")
    if a > 0 and b > 0 and len(verbs) >= 2:
        vecs = [contract_triple(a, _tid(w), b, sem_emb, U, V, R_v) for w in verbs]
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                n1, n2 = np.linalg.norm(vecs[i]), np.linalg.norm(vecs[j])
                if n1 > 1e-8 and n2 > 1e-8:
                    sub_cos.append(float(np.dot(vecs[i], vecs[j]) / (n1 * n2)))

    return {
        "reversal_mean_cos_dir": float(np.mean(rev_cos_dir)) if rev_cos_dir else None,
        "reversal_mean_cos_sym": float(np.mean(rev_cos_sym)) if rev_cos_sym else None,
        "reversal_details": rev_details,
        "functor_sub_mean_cos": float(np.mean(sub_cos)) if sub_cos else None,
        "functor_sub_verbs": verbs,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ex136] device={device}")

    bank = np.load(EX135_DIR / "bank.npz", allow_pickle=True)
    raw_cache = np.load(EX135_DIR / "cache_seed135.npz", allow_pickle=True)
    cache = {}
    for sp in ("tr", "dv", "ev"):
        cache[sp] = {
            "prefixes": raw_cache[f"{sp}_prefixes"],
            "targets": raw_cache[f"{sp}_targets"],
            "log_probs": raw_cache[f"{sp}_log_probs"],
            "pred_embs": raw_cache[f"{sp}_pred_embs"],
            "is_rep": raw_cache[f"{sp}_is_rep"],
        }

    terms = bank["terms"]
    ccg_probs = bank["ccg_tok_probs"]
    e_norm = ex135_study.rms_norm_rows(bank["embedding"].astype(np.float32))
    sem_emb = build_semantic_embeddings(bank["embedding"], dim=SEM_DIM)
    tok_meta = classify_tokens(terms, ccg_probs)

    # 1. Compile DisCoCat operators strictly from the 2,000 construction stories
    print("[ex136] Loading 2,000 construction stories & extracting triples...")
    compile_stories, _, _, _ = ex135_study.load_splits()
    sys.path.insert(0, "/work/teddy")
    from bpe import BPECodec  # noqa: E402
    tokenizer = BPECodec(terms=terms, merges=bank["merges"])

    triples = extract_construction_triples(compile_stories, tokenizer, *tok_meta)
    ops = compile_discocat_operators(triples, sem_emb, seed=136)
    print(f"[ex136] Extracted {len(triples)} construction triples across {len(ops['R_v'])} distinct functors ({time.time()-t0:.1f}s)")

    # 2. Build frozen out-of-fit ex135a Newton residual baseline
    print("[ex136] Building frozen ex135a Newton residual baseline (2-fold OOF on tr)...")
    base_res, tr_lp_base, dv_lp_base, ev_lp_base, tr_tgt, dv_tgt, ev_tgt = build_oof_ex135a_baseline(cache, e_norm, device)
    base_bits_arr = base_res["ev_bits_arr"]
    print(f"[ex136] A_base (ex135a): {base_res['bits']:.4f} bits/tok | Top-1={base_res['top1']*100:.2f}% | Top-32={base_res['top32']*100:.2f}% ({time.time()-t0:.1f}s)")

    # 3. Extract strictly causal features for tr, dv, ev
    print("[ex136] Extracting strictly causal DisCoCat & control features...")
    tr_feats, tr_dists, _ = extract_split_features(cache["tr"]["prefixes"], sem_emb, ops, tok_meta)
    dv_feats, _, _ = extract_split_features(cache["dv"]["prefixes"], sem_emb, ops, tok_meta)
    ev_feats, ev_dists, ev_strata = extract_split_features(cache["ev"]["prefixes"], sem_emb, ops, tok_meta)

    ev_has_triple = ev_dists < 999
    print(f"[ex136] Eval contraction coverage: {ev_has_triple.mean()*100:.2f}% ({ev_has_triple.sum()}/{len(ev_has_triple)}) | "
          f"win<=4: {(ev_dists<=4).mean()*100:.2f}% | win<=16: {(ev_dists<=16).mean()*100:.2f}%")

    # 4. Run 10-arm closed-form Newton ridge matrix
    is_rep = cache["ev"]["is_rep"].astype(bool)
    arms = [
        "B_bag", "C_ordered", "C_ordered_full", "D_product",
        "E_contract", "F_contract_wire", "G_ordered_wire",
        "H_shuffle", "I_symmetric", "J_incomplete",
    ]
    results = {
        "A_base": {
            "bits": base_res["bits"],
            "delta": 0.0,
            "top1": base_res["top1"],
            "top32": base_res["top32"],
            "rep_bits": float(base_bits_arr[is_rep].mean()),
            "new_bits": float(base_bits_arr[~is_rep].mean()),
            "win1_bits": float(base_bits_arr[ev_dists <= 1].mean()) if (ev_dists <= 1).any() else None,
            "win4_bits": float(base_bits_arr[ev_dists <= 4].mean()) if (ev_dists <= 4).any() else None,
            "win16_bits": float(base_bits_arr[ev_dists <= 16].mean()) if (ev_dists <= 16).any() else None,
            "stratum0_bits": float(base_bits_arr[ev_strata == 0].mean()) if (ev_strata == 0).any() else None,
            "stratum1_bits": float(base_bits_arr[ev_strata == 1].mean()) if (ev_strata == 1).any() else None,
            "stratum2_bits": float(base_bits_arr[ev_strata == 2].mean()) if (ev_strata == 2).any() else None,
        }
    }

    print(f"\n{'Arm':<16} {'Bits':>7} {'Delta':>8} {'Top1':>6} {'Win4':>7} {'Win16':>7} {'S0(seen)':>8} {'S1(pair)':>8} {'S2(unseen)':>10} {'lam/a'}")
    print("-" * 98)
    r0 = results["A_base"]
    print(f"{'A_base':<16} {r0['bits']:7.4f} {0.0:+8.4f} {r0['top1']*100:5.2f}% {r0['win4_bits']:7.4f} {r0['win16_bits']:7.4f} {r0['stratum0_bits']:8.4f} {r0['stratum1_bits']:8.4f} {r0['stratum2_bits']:10.4f}  -")

    for name in arms:
        res = fit_newton_ridge(
            tr_feats[name], dv_feats[name], ev_feats[name],
            tr_lp_base, tr_tgt, dv_lp_base, dv_tgt, ev_lp_base, ev_tgt, device,
        )
        eb = res["ev_bits_arr"]
        delta = res["bits"] - base_res["bits"]
        row = {
            "bits": res["bits"],
            "delta": delta,
            "dev_bits": res["dev_bits"],
            "top1": res["top1"],
            "top32": res["top32"],
            "lam": res["lam"],
            "alpha": res["alpha"],
            "rep_bits": float(eb[is_rep].mean()),
            "new_bits": float(eb[~is_rep].mean()),
            "win1_bits": float(eb[ev_dists <= 1].mean()) if (ev_dists <= 1).any() else None,
            "win4_bits": float(eb[ev_dists <= 4].mean()) if (ev_dists <= 4).any() else None,
            "win16_bits": float(eb[ev_dists <= 16].mean()) if (ev_dists <= 16).any() else None,
            "stratum0_bits": float(eb[ev_strata == 0].mean()) if (ev_strata == 0).any() else None,
            "stratum1_bits": float(eb[ev_strata == 1].mean()) if (ev_strata == 1).any() else None,
            "stratum2_bits": float(eb[ev_strata == 2].mean()) if (ev_strata == 2).any() else None,
        }
        results[name] = row
        print(f"{name:<16} {row['bits']:7.4f} {delta:+8.4f} {row['top1']*100:5.2f}% {row['win4_bits']:7.4f} {row['win16_bits']:7.4f} {row['stratum0_bits']:8.4f} {row['stratum1_bits']:8.4f} {row['stratum2_bits']:10.4f}  {res['lam']}/{res['alpha']}")

    # 5. Role-order & functor-substitution probes
    probes = run_role_order_probes(ops, sem_emb, terms)
    print("\n[ex136] Role-order & Functor-substitution probes:")
    print(f"  Argument reversal mean cos(c(A,v,B), c(B,v,A)) : directional={probes['reversal_mean_cos_dir']:.4f} vs symmetric={probes['reversal_mean_cos_sym']:.4f}")
    print(f"  Functor substitution mean cos (same A,B, diff v): {probes['functor_sub_mean_cos']:.4f}")

    summary = {
        "n_construction_triples": len(triples),
        "n_functors": len(ops["R_v"]),
        "eval_coverage": float(ev_has_triple.mean()),
        "eval_win4_frac": float((ev_dists <= 4).mean()),
        "eval_win16_frac": float((ev_dists <= 16).mean()),
        "stratum_counts": {
            "S0_seen_triple": int((ev_strata == 0).sum()),
            "S1_unseen_pair_known_av_vb": int((ev_strata == 1).sum()),
            "S2_unseen_av_or_vb": int((ev_strata == 2).sum()),
            "S3_unseen_functor": int((ev_strata == 3).sum()),
        },
        "arms": results,
        "probes": probes,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"\n[ex136] Saved {OUT_DIR / 'results.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
