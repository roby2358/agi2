"""ex137 (schema-disc-bbzi): Zero-gradient discovery of multi-step narrative/procedural schemas on TinyStories.

Stage 1 — Event-level schema discovery & evaluation (2,000 construction stories -> 100 held-out eval stories):
  Extracts causal clause events e_t = (s_t, r_t, o_t) using ex136's autonomous CCG parser,
  clusters predicates into K=24 construction-only verb clusters, and applies window-relative
  entity canonicalization (A, B, C, ... in order of first appearance within each schema window).

  Arms (all predicting common target space: next predicate cluster r', next subject rel-role s',
  next object rel-role o' where rel-role in {A, B, C, D, NEW}):
    A_unigram         : marginal prior
    B_verb1           : 1-step verb cluster history (entity-blind)
    C_verb3           : up to 3-step verb cluster history (entity-blind)
    D_lexical1        : raw lexical (subj_tok, verb_tok, obj_tok) 1-step (no abstraction)
    E_relational1     : 1-step canonicalized relational event
    F_relational3     : up to 3-step canonicalized relational schema (with Kneser-Ney-style backoff)
    H_clause_shuffle  : 3-step relational schema compiled on clause-order-shuffled construction stories
    I_binding_shuffle : 3-step relational schema compiled with entity IDs permuted per clause
    J_typed3          : 3-step relational schema + discovered noun-cluster entity types (4 clusters)

Stage 2 — Integration with frozen ex136 C_ordered on held-out BPE next-token prediction:
  Emits causal schema forecast f_t (frozen until next clause reduction) and fits closed-form
  per-token Newton ridge on top of frozen ex136 C_ordered.

Also saves poyaysis/ex137/schemas.json with top high-support discovered multi-step schemas.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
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
EX136_DIR = ROOT / "poyaysis" / "ex136"
OUT_DIR = ROOT / "poyaysis" / "ex137"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EX135_DIR))
sys.path.insert(0, "/work/teddy")
from bpe import BPECodec  # noqa: E402

def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ex135_study = _load_mod("ex135_study", EX135_DIR / "study.py")
ex135a = _load_mod("ex135a_study", EX135A_DIR / "study.py")
ex136 = _load_mod("ex136_study", EX136_DIR / "study.py")

N_VERB_CLUSTERS = 24
N_NOUN_TYPES = 4
MAX_REL_SLOTS = 4  # A=0, B=1, C=2, D=3, NEW=4
N_SLOT_OUTCOMES = MAX_REL_SLOTS + 1


def kmeans_cosine(X: np.ndarray, k: int, seed: int = 137, n_iter: int = 30):
    """Deterministic zero-gradient spherical k-means on L2-normalized rows."""
    rng = np.random.RandomState(seed)
    n, d = X.shape
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-8)
    # k-means++ init
    centers = np.empty((k, d), dtype=np.float64)
    idx0 = rng.randint(0, n)
    centers[0] = Xn[idx0]
    for c in range(1, k):
        sims = Xn @ centers[:c].T
        dists = np.maximum(1.0 - sims.max(axis=1), 1e-8)
        probs = dists / dists.sum()
        centers[c] = Xn[rng.choice(n, p=probs)]
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        sims = Xn @ centers.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            mask = labels == c
            if mask.any():
                m = Xn[mask].mean(axis=0)
                centers[c] = m / max(np.linalg.norm(m), 1e-8)
    return labels, centers


def extract_story_events(
    stories: list[str],
    tokenizer: BPECodec,
    tok_meta: tuple,
):
    """Extract ordered sequence of causal (subj_tok, verb_tok, obj_tok, end_pos) events per story."""
    is_start, is_punct, ccg_cat, clean_str = tok_meta
    all_story_events = []
    for story in stories:
        ids = tokenizer.encode_text(story)
        words = []
        cur_head = -1
        cur_str = ""
        for pos, tid in enumerate(ids):
            tid = int(tid)
            if tid == 0:
                continue
            if is_start[tid]:
                if cur_head != -1:
                    words.append((cur_head, cur_str, int(ccg_cat[cur_head]), bool(is_punct[cur_head]), pos - 1))
                if is_punct[tid]:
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
        if cur_head != -1:
            words.append((cur_head, cur_str, int(ccg_cat[cur_head]), bool(is_punct[cur_head]), len(ids) - 1))

        events = []
        open_subj = -1
        open_verb = -1
        for head_tok, wstr, cat, is_p, end_pos in words:
            if is_p:
                if wstr in {".", "!", "?", "⏎"}:
                    open_subj = -1
                    open_verb = -1
                continue
            if cat == 0:
                if open_subj == -1:
                    open_subj = head_tok
                elif open_verb != -1:
                    events.append((open_subj, open_verb, head_tok, end_pos))
                    open_subj = head_tok
                    open_verb = -1
                else:
                    open_subj = head_tok
            elif cat == 2:
                if open_subj != -1:
                    open_verb = head_tok
        all_story_events.append(events)
    return all_story_events


def canonicalize_window(hist_events: list[tuple[int, int, int]], verb_to_cluster: dict, noun_to_type: dict | None = None):
    """Window-relative canonicalization: assign A=0, B=1, C=2, D=3 in order of first appearance in hist_events."""
    ent_map = {}
    canon = []
    for s, v, o in hist_events:
        if s not in ent_map:
            ent_map[s] = len(ent_map) if len(ent_map) < MAX_REL_SLOTS else MAX_REL_SLOTS
        if o not in ent_map:
            ent_map[o] = len(ent_map) if len(ent_map) < MAX_REL_SLOTS else MAX_REL_SLOTS
        rc = verb_to_cluster.get(v, 0)
        if noun_to_type is not None:
            canon.append((ent_map[s], noun_to_type.get(s, 0), rc, ent_map[o], noun_to_type.get(o, 0)))
        else:
            canon.append((ent_map[s], rc, ent_map[o]))
    return tuple(canon), ent_map


def map_target(nxt: tuple[int, int, int], ent_map: dict, verb_to_cluster: dict):
    """Map next event (s', v', o') into common target space (s_slot, r_cluster, o_slot)."""
    s, v, o = nxt
    s_slot = ent_map.get(s, MAX_REL_SLOTS)  # MAX_REL_SLOTS == NEW
    o_slot = ent_map.get(o, MAX_REL_SLOTS)
    r_c = verb_to_cluster.get(v, 0)
    return (s_slot, r_c, o_slot)


class SchemaModel:
    """Zero-gradient smoothed n-gram backoff model over canonicalized event windows."""

    def __init__(self, mode: str, verb_to_cluster: dict, noun_to_type: dict | None = None, alpha: float = 0.5):
        self.mode = mode
        self.v2c = verb_to_cluster
        self.n2t = noun_to_type
        self.alpha = alpha

        # Counts by history length h in {0, 1, 2, 3}
        self.pred_counts = [defaultdict(Counter) for _ in range(4)]
        self.subj_counts = [defaultdict(Counter) for _ in range(4)]
        self.obj_counts = [defaultdict(Counter) for _ in range(4)]
        self.joint_counts = [defaultdict(Counter) for _ in range(4)]
        self.story_support = defaultdict(set)  # (h, key, tgt) -> set of story_ids
        self.examples = defaultdict(list)      # (h, key, tgt) -> sample story_ids

    def _make_key(self, hist: list[tuple[int, int, int]]):
        if self.mode in ("A_unigram",):
            return (), {}
        if self.mode in ("B_verb1", "C_verb3"):
            _, ent_map = canonicalize_window(hist, self.v2c, None)
            key = tuple(self.v2c.get(e[1], 0) for e in hist)
            return key, ent_map
        if self.mode == "D_lexical1":
            _, ent_map = canonicalize_window(hist, self.v2c, None)
            return tuple(hist), ent_map
        if self.mode == "J_typed3":
            return canonicalize_window(hist, self.v2c, self.n2t)
        return canonicalize_window(hist, self.v2c, None)

    def fit(self, story_events: list[list[tuple[int, int, int, int]]], max_h: int = 3):
        for sid, evs in enumerate(story_events):
            triples = [(e[0], e[1], e[2]) for e in evs]
            for i in range(len(triples)):
                nxt = triples[i]
                for h in range(0, min(max_h, i) + 1):
                    if self.mode == "A_unigram" and h > 0:
                        continue
                    if self.mode in ("B_verb1", "D_lexical1", "E_relational1") and h > 1:
                        continue
                    hist = triples[i - h : i]
                    key, ent_map = self._make_key(hist)
                    tgt = map_target(nxt, ent_map, self.v2c)
                    s_t, r_t, o_t = tgt
                    self.pred_counts[h][key][r_t] += 1
                    self.subj_counts[h][key][s_t] += 1
                    self.obj_counts[h][key][o_t] += 1
                    self.joint_counts[h][key][tgt] += 1
                    if h >= 2:
                        self.story_support[(h, key, tgt)].add(sid)
                        if len(self.examples[(h, key, tgt)]) < 3:
                            self.examples[(h, key, tgt)].append((sid, i))

    def _dist_from_counter(self, cnt: Counter, k: int, backoff_p: np.ndarray, lam: float):
        tot = sum(cnt.values())
        if tot == 0:
            return backoff_p
        p = np.zeros(k, dtype=np.float64)
        for idx, c in cnt.items():
            p[idx] = c
        # Dirichlet smoothing toward backoff
        return (p + lam * backoff_p) / (tot + lam)

    def predict(self, hist_full: list[tuple[int, int, int]], max_h: int = 3):
        """Return (p_pred [K], p_subj [5], p_obj [5], matched_h, support, ent_map)."""
        # Start from h=0 unigram
        p_r = self._dist_from_counter(self.pred_counts[0][()], N_VERB_CLUSTERS, np.full(N_VERB_CLUSTERS, 1.0 / N_VERB_CLUSTERS), 1.0)
        p_s = self._dist_from_counter(self.subj_counts[0][()], N_SLOT_OUTCOMES, np.full(N_SLOT_OUTCOMES, 1.0 / N_SLOT_OUTCOMES), 1.0)
        p_o = self._dist_from_counter(self.obj_counts[0][()], N_SLOT_OUTCOMES, np.full(N_SLOT_OUTCOMES, 1.0 / N_SLOT_OUTCOMES), 1.0)

        matched_h = 0
        support = 0
        last_ent_map = {}

        lim = min(max_h, len(hist_full))
        if self.mode == "A_unigram":
            lim = 0
        elif self.mode in ("B_verb1", "D_lexical1", "E_relational1"):
            lim = min(1, lim)

        for h in range(1, lim + 1):
            hist = hist_full[-h:]
            key, ent_map = self._make_key(hist)
            last_ent_map = ent_map
            cnt_r = self.pred_counts[h].get(key)
            if cnt_r:
                tot = sum(cnt_r.values())
                matched_h = h
                support = tot
                lam = 4.0 * h  # stronger shrinkage for longer windows
                p_r = self._dist_from_counter(cnt_r, N_VERB_CLUSTERS, p_r, lam)
                p_s = self._dist_from_counter(self.subj_counts[h][key], N_SLOT_OUTCOMES, p_s, lam)
                p_o = self._dist_from_counter(self.obj_counts[h][key], N_SLOT_OUTCOMES, p_o, lam)

        return p_r, p_s, p_o, matched_h, support, last_ent_map


def evaluate_stage1(model: SchemaModel, eval_story_events: list[list[tuple[int, int, int, int]]]):
    """Evaluate next-event prediction on held-out stories (only positions with >= 1 prior event)."""
    nll_r, nll_s, nll_o = [], [], []
    acc_s, acc_o, acc_ret_s, acc_ret_o = [], [], [], []
    top5_r, mrr_r = [], []
    matched_hs = []
    cov_h2 = 0
    total = 0

    for evs in eval_story_events:
        triples = [(e[0], e[1], e[2]) for e in evs]
        for i in range(1, len(triples)):
            hist = triples[:i]
            nxt = triples[i]
            p_r, p_s, p_o, mh, sup, ent_map = model.predict(hist)
            # Evaluate in the canonicalized target space of the 3-event window (common target space!)
            ref_hist = hist[-3:]
            _, ref_map = canonicalize_window(ref_hist, model.v2c, None)
            # If model used shorter window, remap its slot probs into ref_map?
            # Wait: for fair comparison, evaluate each model on its own window's ent_map ONLY if
            # all models use the SAME window for target mapping. Let's use 1-event vs 3-event consistently:
            # Map target using the last-3 window; for models whose ent_map is a subset (h=1), slots align
            # on the most recent event. To be 100% exact, remap ent_map -> ref_map!
            s_t, r_t, o_t = map_target(nxt, ref_map, model.v2c)

            # Remap p_s, p_o from model's ent_map to ref_map
            if ent_map and ent_map != ref_map:
                inv_m = {slot: tok for tok, slot in ent_map.items() if slot < MAX_REL_SLOTS}
                p_s_rem = np.zeros(N_SLOT_OUTCOMES, dtype=np.float64)
                p_o_rem = np.zeros(N_SLOT_OUTCOMES, dtype=np.float64)
                for sl, pr in enumerate(p_s):
                    if sl < MAX_REL_SLOTS and sl in inv_m and inv_m[sl] in ref_map:
                        p_s_rem[ref_map[inv_m[sl]]] += pr
                    else:
                        p_s_rem[MAX_REL_SLOTS] += pr
                for sl, pr in enumerate(p_o):
                    if sl < MAX_REL_SLOTS and sl in inv_m and inv_m[sl] in ref_map:
                        p_o_rem[ref_map[inv_m[sl]]] += pr
                    else:
                        p_o_rem[MAX_REL_SLOTS] += pr
                p_s = np.maximum(p_s_rem, 1e-9)
                p_s /= p_s.sum()
                p_o = np.maximum(p_o_rem, 1e-9)
                p_o /= p_o.sum()

            nll_r.append(-math.log2(max(p_r[r_t], 1e-9)))
            nll_s.append(-math.log2(max(p_s[s_t], 1e-9)))
            nll_o.append(-math.log2(max(p_o[o_t], 1e-9)))

            order_r = np.argsort(-p_r)
            rank_r = int(np.where(order_r == r_t)[0][0]) + 1
            mrr_r.append(1.0 / rank_r)
            top5_r.append(1.0 if rank_r <= 5 else 0.0)

            acc_s.append(1.0 if int(np.argmax(p_s)) == s_t else 0.0)
            acc_o.append(1.0 if int(np.argmax(p_o)) == o_t else 0.0)
            if s_t < MAX_REL_SLOTS:
                acc_ret_s.append(1.0 if int(np.argmax(p_s)) == s_t else 0.0)
            if o_t < MAX_REL_SLOTS:
                acc_ret_o.append(1.0 if int(np.argmax(p_o)) == o_t else 0.0)

            matched_hs.append(mh)
            if mh >= 2:
                cov_h2 += 1
            total += 1

    return {
        "n_events": total,
        "pred_bits": float(np.mean(nll_r)),
        "subj_bits": float(np.mean(nll_s)),
        "obj_bits": float(np.mean(nll_o)),
        "total_bits": float(np.mean(nll_r) + np.mean(nll_s) + np.mean(nll_o)),
        "pred_mrr": float(np.mean(mrr_r)),
        "pred_top5": float(np.mean(top5_r)),
        "subj_acc": float(np.mean(acc_s)),
        "obj_acc": float(np.mean(acc_o)),
        "ret_subj_acc": float(np.mean(acc_ret_s)) if acc_ret_s else 0.0,
        "ret_obj_acc": float(np.mean(acc_ret_o)) if acc_ret_o else 0.0,
        "mean_matched_h": float(np.mean(matched_hs)),
        "cov_h2_plus": cov_h2 / max(total, 1),
    }


def extract_prefix_schema_features(
    prefixes: np.ndarray,
    model: SchemaModel,
    sem_emb: np.ndarray,
    tok_meta: tuple,
):
    """For each 32-token prefix, causally extract completed events and emit schema forecast f_t."""
    is_start, is_punct, ccg_cat, clean_str = tok_meta
    n = len(prefixes)
    # Forecast dim: p_r (24) + p_s (5) + p_o (5) + [H_r, log1p(sup), matched_h/3] (3) + proj_subj (16) + proj_obj (16) = 69
    out = np.zeros((n, N_VERB_CLUSTERS + N_SLOT_OUTCOMES * 2 + 3 + 32), dtype=np.float32)

    for i in range(n):
        toks = prefixes[i]
        # Extract finalized words (strictly causal)
        words = []
        cur_head = -1
        cur_str = ""
        for pos in range(len(toks)):
            tid = int(toks[pos])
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

        events = []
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
                    events.append((open_subj, open_verb, head_tok))
                    open_subj = head_tok
                    open_verb = -1
                else:
                    open_subj = head_tok
            elif cat == 2:
                if open_subj != -1:
                    open_verb = head_tok

        if not events:
            continue

        p_r, p_s, p_o, mh, sup, ent_map = model.predict(events)
        H_r = float(-np.sum(p_r * np.log2(np.maximum(p_r, 1e-9))))
        off = 0
        out[i, off : off + N_VERB_CLUSTERS] = p_r
        off += N_VERB_CLUSTERS
        out[i, off : off + N_SLOT_OUTCOMES] = p_s
        off += N_SLOT_OUTCOMES
        out[i, off : off + N_SLOT_OUTCOMES] = p_o
        off += N_SLOT_OUTCOMES
        out[i, off] = H_r
        out[i, off + 1] = math.log1p(sup)
        out[i, off + 2] = mh / 3.0
        off += 3

        # Project returning-entity distributions into top-16 semantic embedding space
        inv_m = {slot: tok for tok, slot in ent_map.items() if slot < MAX_REL_SLOTS}
        e_s = np.zeros(16, dtype=np.float32)
        e_o = np.zeros(16, dtype=np.float32)
        for sl, tok in inv_m.items():
            e_s += float(p_s[sl]) * sem_emb[tok, :16]
            e_o += float(p_o[sl]) * sem_emb[tok, :16]
        out[i, off : off + 16] = e_s
        out[i, off + 16 : off + 32] = e_o

    return out


def dump_top_schemas(
    model_f: SchemaModel,
    model_e: SchemaModel,
    verb_cluster_names: list[str],
    compile_stories: list[str],
    top_n: int = 25,
):
    """Export top high-support discovered multi-step schemas to schemas.json."""
    slot_names = ["A", "B", "C", "D", "NEW"]
    items = []
    for (h, key, tgt), sids in model_f.story_support.items():
        if h < 2 or len(sids) < 5:
            continue
        tot_key = sum(model_f.joint_counts[h][key].values())
        cnt_tgt = model_f.joint_counts[h][key][tgt]
        p_cond = cnt_tgt / max(tot_key, 1)

        # Shorter-history (h=1) probability
        key1 = (key[-1],)
        tot1 = sum(model_e.joint_counts[1][key1].values())
        cnt1 = model_e.joint_counts[1][key1][tgt] if tot1 > 0 else 0
        p_short = (cnt1 + 0.5) / (tot1 + 10.0)
        info_gain = math.log2(max(p_cond, 1e-6) / max(p_short, 1e-6))

        seq_str = " -> ".join(f"({slot_names[s]}, {verb_cluster_names[r]}, {slot_names[o]})" for s, r, o in key)
        nxt_str = f"({slot_names[tgt[0]]}, {verb_cluster_names[tgt[1]]}, {slot_names[tgt[2]]})"
        ex_passages = [compile_stories[sid][:180].replace("\n", " ") for sid, _ in model_f.examples[(h, key, tgt)]]

        items.append({
            "history_len": h,
            "canonical_sequence": seq_str,
            "predicted_next": nxt_str,
            "distinct_story_support": len(sids),
            "count": cnt_tgt,
            "cond_prob": round(p_cond, 4),
            "short_prob": round(p_short, 4),
            "info_gain_bits": round(info_gain, 4),
            "examples": ex_passages,
        })

    items.sort(key=lambda x: (x["distinct_story_support"] * max(x["info_gain_bits"], 0.0)), reverse=True)
    return items[:top_n]


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ex137] device={device}")

    bank = np.load(EX135_DIR / "bank.npz", allow_pickle=True)
    raw_cache = np.load(EX135_DIR / "cache_seed135.npz", allow_pickle=True)
    cache = {
        sp: {
            "prefixes": raw_cache[f"{sp}_prefixes"],
            "targets": raw_cache[f"{sp}_targets"],
            "log_probs": raw_cache[f"{sp}_log_probs"],
            "pred_embs": raw_cache[f"{sp}_pred_embs"],
            "is_rep": raw_cache[f"{sp}_is_rep"],
        }
        for sp in ("tr", "dv", "ev")
    }

    terms = bank["terms"]
    ccg_probs = bank["ccg_tok_probs"]
    e_norm = ex135_study.rms_norm_rows(bank["embedding"].astype(np.float32))
    sem_emb = ex136.build_semantic_embeddings(bank["embedding"], dim=64)
    tok_meta = ex136.classify_tokens(terms, ccg_probs)
    tokenizer = BPECodec(terms=terms, merges=bank["merges"])

    # 1. Load splits & extract story-level clause events
    compile_stories, train_stories, dev_stories, eval_stories = ex135_study.load_splits()
    comp_events = extract_story_events(compile_stories, tokenizer, tok_meta)
    eval_events = extract_story_events(eval_stories, tokenizer, tok_meta)

    n_comp_ev = sum(len(e) for e in comp_events)
    n_eval_ev = sum(len(e) for e in eval_events)
    print(f"[ex137] Extracted {n_comp_ev} construction events ({len(compile_stories)} stories) | {n_eval_ev} eval events ({len(eval_stories)} stories)")

    # 2. Cluster verbs (K=24) and nouns (K=4) strictly on construction vocabulary
    verb_counts = Counter(e[1] for evs in comp_events for e in evs)
    noun_counts = Counter(tok for evs in comp_events for e in evs for tok in (e[0], e[2]))
    verb_ids = sorted(verb_counts.keys())
    noun_ids = sorted(noun_counts.keys())

    v_labels, _ = kmeans_cosine(sem_emb[verb_ids].astype(np.float64), N_VERB_CLUSTERS, seed=137)
    n_labels, _ = kmeans_cosine(sem_emb[noun_ids].astype(np.float64), N_NOUN_TYPES, seed=137)
    v2c = {vid: int(lbl) for vid, lbl in zip(verb_ids, v_labels)}
    n2t = {nid: int(lbl) for nid, lbl in zip(noun_ids, n_labels)}

    # Name each verb cluster by its top-2 most frequent verbs
    vc_members = defaultdict(list)
    for vid, c in v2c.items():
        vc_members[c].append((verb_counts[vid], str(terms[vid]).lstrip("▁")))
    verb_cluster_names = []
    for c in range(N_VERB_CLUSTERS):
        top2 = [w for _, w in sorted(vc_members[c], reverse=True)[:2]]
        verb_cluster_names.append(f"V{c}({'/'.join(top2)})")

    # 3. Build Stage 1 models + nulls
    rng = random.Random(137)
    # H_clause_shuffle: shuffle clause order within each construction story
    comp_clause_shuf = []
    for evs in comp_events:
        cp = list(evs)
        rng.shuffle(cp)
        comp_clause_shuf.append(cp)

    # I_binding_shuffle: randomly permute entity IDs independently per clause (destroys cross-event binding)
    comp_bind_shuf = []
    all_nouns = list(noun_ids)
    for evs in comp_events:
        cp = []
        for s, v, o, pos in evs:
            cp.append((rng.choice(all_nouns), v, rng.choice(all_nouns), pos))
        comp_bind_shuf.append(cp)

    stage1_configs = [
        ("A_unigram", comp_events, None),
        ("B_verb1", comp_events, None),
        ("C_verb3", comp_events, None),
        ("D_lexical1", comp_events, None),
        ("E_relational1", comp_events, None),
        ("F_relational3", comp_events, None),
        ("H_clause_shuffle", comp_clause_shuf, None),
        ("I_binding_shuffle", comp_bind_shuf, None),
        ("J_typed3", comp_events, n2t),
    ]

    models = {}
    stage1_res = {}
    print(f"\n=== Stage 1: Held-Out Next-Event Prediction ({n_eval_ev} eval events) ===")
    print(f"{'Arm':<18} {'TotBits':>8} {'PredB':>7} {'SubjB':>7} {'ObjB':>7} {'PredMRR':>8} {'SubjAcc':>8} {'RetSubj':>8} {'CovH>=2':>8}")
    print("-" * 92)
    for name, data, nt in stage1_configs:
        m = SchemaModel(name, v2c, nt)
        m.fit(data, max_h=3)
        models[name] = m
        r = evaluate_stage1(m, eval_events)
        stage1_res[name] = r
        print(f"{name:<18} {r['total_bits']:8.4f} {r['pred_bits']:7.4f} {r['subj_bits']:7.4f} {r['obj_bits']:7.4f} "
              f"{r['pred_mrr']:8.4f} {r['subj_acc']*100:7.2f}% {r['ret_subj_acc']*100:7.2f}% {r['cov_h2_plus']*100:7.2f}%")

    # Export top discovered multi-step schemas
    top_schemas = dump_top_schemas(models["F_relational3"], models["E_relational1"], verb_cluster_names, compile_stories, top_n=25)
    (OUT_DIR / "schemas.json").write_text(json.dumps(top_schemas, indent=2), encoding="utf8")
    print(f"\n[ex137] Top 5 discovered multi-step schemas (saved 25 to schemas.json):")
    for sc in top_schemas[:5]:
        print(f"  [{sc['distinct_story_support']:3d} stories | p={sc['cond_prob']:.2f} | +{sc['info_gain_bits']:.2f}b] "
              f"{sc['canonical_sequence']}  ==>  {sc['predicted_next']}")

    # 4. Stage 2: Integration with frozen ex135a baseline on BPE next-token prediction
    print("\n=== Stage 2: BPE Integration on top of frozen ex135a Newton baseline ===")
    base_res, tr_lp_base, dv_lp_base, ev_lp_base, tr_tgt, dv_tgt, ev_tgt = ex136.build_oof_ex135a_baseline(cache, e_norm, device)
    is_rep = cache["ev"]["is_rep"].astype(bool)
    base_bits_arr = base_res["ev_bits_arr"]

    stage2_arms = [
        ("L_verb3", models["C_verb3"]),
        ("M_relational1", models["E_relational1"]),
        ("N_relational3", models["F_relational3"]),
        ("O_clause_shuffle", models["H_clause_shuffle"]),
        ("P_binding_shuffle", models["I_binding_shuffle"]),
        ("Q_typed3", models["J_typed3"]),
    ]

    stage2_res = {
        "K_base_ex135a": {
            "bits": base_res["bits"],
            "delta": 0.0,
            "top1": base_res["top1"],
            "top32": base_res["top32"],
            "rep_bits": float(base_bits_arr[is_rep].mean()),
            "new_bits": float(base_bits_arr[~is_rep].mean()),
        }
    }
    print(f"{'Arm':<18} {'Bits':>7} {'Delta':>8} {'Top1':>7} {'RepB':>7} {'NewB':>7} {'lam/a'}")
    print("-" * 68)
    print(f"{'K_base_ex135a':<18} {base_res['bits']:7.4f} {0.0:+8.4f} {base_res['top1']*100:6.2f}% {stage2_res['K_base_ex135a']['rep_bits']:7.4f} {stage2_res['K_base_ex135a']['new_bits']:7.4f}  -")

    for name, m in stage2_arms:
        x_tr = extract_prefix_schema_features(cache["tr"]["prefixes"], m, sem_emb, tok_meta)
        x_dv = extract_prefix_schema_features(cache["dv"]["prefixes"], m, sem_emb, tok_meta)
        x_ev = extract_prefix_schema_features(cache["ev"]["prefixes"], m, sem_emb, tok_meta)
        res = ex136.fit_newton_ridge(x_tr, x_dv, x_ev, tr_lp_base, tr_tgt, dv_lp_base, dv_tgt, ev_lp_base, ev_tgt, device)
        eb = res["ev_bits_arr"]
        delta = res["bits"] - base_res["bits"]
        stage2_res[name] = {
            "bits": res["bits"],
            "delta": delta,
            "top1": res["top1"],
            "top32": res["top32"],
            "rep_bits": float(eb[is_rep].mean()),
            "new_bits": float(eb[~is_rep].mean()),
            "lam": res["lam"],
            "alpha": res["alpha"],
        }
        print(f"{name:<18} {res['bits']:7.4f} {delta:+8.4f} {res['top1']*100:6.2f}% {stage2_res[name]['rep_bits']:7.4f} {stage2_res[name]['new_bits']:7.4f}  {res['lam']}/{res['alpha']}")

    summary = {
        "n_comp_events": n_comp_ev,
        "n_eval_events": n_eval_ev,
        "verb_cluster_names": verb_cluster_names,
        "stage1": stage1_res,
        "stage2": stage2_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"\n[ex137] Saved results.json & schemas.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
