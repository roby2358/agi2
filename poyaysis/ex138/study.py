"""ex138 (schema-bind-fkxj): Three-memory separation of abstract schemas, filler bindings, and story relations.

Architecture:
  1. Schema memory S   : Abstract de-lexicalized event transitions (compiled once on 2,000 construction stories)
                         with function-word stop-list filtered out of predicate slots.
  2. Filler memory B_t : Per-story slot-to-concrete-entity binding table (slot -> BPE token ID).
  3. Relational mem R_t: Per-story relation table mapping (subj_slot, pred_cluster) -> obj_slot,
                         plus construction-compiled predicate-pair transition matrix P(r_query | r_prev)
                         (e.g. 'found' queries prior 'lost' bindings!).

Evaluates:
  Stage 1 — Held-out TinyStories BPE next-token prediction (20,376 eval tokens) on top of frozen ex135a:
    A_base           : Frozen ex135a Newton residual baseline
    D_lexical        : Un-separated lexical (subj_tok, verb_tok) -> obj_tok memory
    E_relation       : Per-story relational memory R_t + filler memory B_t
    F_schema1        : 1-event schema S_1 + B_t
    G_schema3        : 3-event schema S_3 + B_t
    H_combined       : G_schema3 + E_relation + B_t (complete 3-memory architecture)
    I_random_binding : H_combined with permuted filler addresses B_t at readout
    J_order_shuffle  : H_combined compiled on clause-order-shuffled construction stories
    K_verb_only      : Verb history + recency-based entity selection

  Stage 2 — Counterfactual Binding-Reversal & Relation-Interference Fixtures (24 independent families):
    Fixture 1: Simple binding reversal ("Lily lost her boat. Ben lost his kite. ... Lily finally found her ___")
    Fixture 2: Same-actor relation interference ("Lily lost her boat. Lily painted her kite. ... Lily finally found her ___")
    Reports both-world reversal accuracy, D_bind log-odds margin (bits), and Rebinding Equivariance.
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
EX137_DIR = ROOT / "poyaysis" / "ex137"
OUT_DIR = ROOT / "poyaysis" / "ex138"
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
ex137 = _load_mod("ex137_study", EX137_DIR / "study.py")

# Clean predicate filter: exclude function words / prepositions / conjunctions from verb slots
STOP_PREDICATES = {
    "and", "or", "but", "with", "around", "in", "on", "to", "of", "for", "from", "at", "by",
    "into", "onto", "over", "under", "about", "after", "before", "that", "which", "who",
    "the", "a", "an", "his", "her", "its", "their", "my", "your", "our", "this", "these",
    "was", "were", "is", "are", "be", "been", "being", "very", "so", "too", "then", "there",
}

N_VERB_CLUSTERS = 24
MAX_SLOTS = 6  # A..F + NEW


def extract_clean_events_from_tokens(
    toks: np.ndarray,
    tok_meta: tuple,
    causal_drop_last: bool = True,
):
    """Extract clean (subj_tok, verb_tok, obj_tok) events and current open (open_subj, open_verb) from tokens."""
    is_start, is_punct, ccg_cat, clean_str = tok_meta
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
    if not causal_drop_last and cur_head != -1:
        words.append((cur_head, cur_str, int(ccg_cat[cur_head]), bool(is_punct[cur_head])))

    events = []
    open_subj = -1
    open_verb = -1
    recent_nouns = []
    for head_tok, wstr, cat, is_p in words:
        if is_p:
            if wstr in {".", "!", "?", "⏎"}:
                open_subj = -1
                open_verb = -1
            continue
        if wstr in STOP_PREDICATES:
            continue
        if cat == 0:
            recent_nouns.append(head_tok)
            if open_subj == -1:
                open_subj = head_tok
            elif open_verb != -1:
                events.append((open_subj, open_verb, head_tok))
                open_subj = head_tok
                open_verb = -1
            else:
                open_subj = head_tok
        elif cat in (2, 3):
            if open_subj != -1:
                open_verb = head_tok

    return events, open_subj, open_verb, recent_nouns


class ThreeMemorySystem:
    """Zero-gradient 3-memory architecture: Schema S, Filler B_t, Relational R_t."""

    def __init__(self, v2c: dict, sem_emb: np.ndarray, vocab_size: int):
        self.v2c = v2c
        self.sem_emb = sem_emb
        self.vocab_size = vocab_size

        # Schema memory S (h=1, 2, 3)
        self.s_subj = [defaultdict(Counter) for _ in range(4)]
        self.s_obj = [defaultdict(Counter) for _ in range(4)]
        self.s_pred = [defaultdict(Counter) for _ in range(4)]

        # Lexical un-separated memory (D_lexical): (subj_tok, verb_tok) -> Counter(obj_tok)
        self.lex_mem = defaultdict(Counter)

        # Cross-predicate binding compatibility M[r_query, r_prev]:
        # How often a story with (A, r_prev, B) later has (A, r_query, B)!
        self.rel_compat = np.ones((N_VERB_CLUSTERS, N_VERB_CLUSTERS), dtype=np.float64) * 0.5
        self.rel_prev_tot = np.ones(N_VERB_CLUSTERS, dtype=np.float64) * (0.5 * N_VERB_CLUSTERS)

        # Verb-only memory for K_verb_only
        self.verb_pred = [defaultdict(Counter) for _ in range(4)]

    def fit(self, story_events: list[list[tuple[int, int, int]]]):
        for evs in story_events:
            # 1. Fit lexical memory & cross-predicate object-reuse compatibility M[r_query, r_prev]
            seen_so = defaultdict(list)  # (s, o) -> list of r_prev
            for s, v, o in evs:
                self.lex_mem[(s, v)][o] += 1
                rc = self.v2c.get(v, 0)
                for r_prev in seen_so.get((s, o), []):
                    self.rel_compat[rc, r_prev] += 1.0
                    self.rel_prev_tot[r_prev] += 1.0
                seen_so[(s, o)].append(rc)

            # 2. Fit schema memory S and verb-only memory
            for i in range(len(evs)):
                nxt = evs[i]
                for h in range(0, min(3, i) + 1):
                    hist = evs[i - h : i]
                    canon, ent_map = ex137.canonicalize_window(hist, self.v2c, None)
                    s_t, r_t, o_t = ex137.map_target(nxt, ent_map, self.v2c)
                    self.s_subj[h][canon][s_t] += 1
                    self.s_obj[h][canon][o_t] += 1
                    self.s_pred[h][canon][r_t] += 1

                    vkey = tuple(self.v2c.get(e[1], 0) for e in hist)
                    self.verb_pred[h][vkey][r_t] += 1

        # Normalize cross-predicate compatibility into PMI-like weights
        p_joint = self.rel_compat / self.rel_compat.sum()
        p_q = p_joint.sum(axis=1, keepdims=True)
        p_p = p_joint.sum(axis=0, keepdims=True)
        self.rel_pmi = np.maximum(np.log2(np.maximum(p_joint, 1e-12) / np.maximum(p_q * p_p, 1e-12)), 0.0)
        # Also give self-relation and semantic verb similarity a gentle floor
        self.rel_pmi += 0.25 * np.eye(N_VERB_CLUSTERS)

    def _schema_slot_dist(self, events: list[tuple[int, int, int]], max_h: int):
        """Predict abstract slot distributions p_s, p_o (length 5: A,B,C,D,NEW) from schema memory S."""
        def _norm(cnt, k, backoff, lam):
            tot = sum(cnt.values())
            if tot == 0:
                return backoff
            p = np.zeros(k, dtype=np.float64)
            for idx, c in cnt.items():
                p[idx] = c
            return (p + lam * backoff) / (tot + lam)

        p_s = _norm(self.s_subj[0][()], 5, np.full(5, 0.2), 1.0)
        p_o = _norm(self.s_obj[0][()], 5, np.full(5, 0.2), 1.0)
        last_map = {}
        for h in range(1, min(max_h, len(events)) + 1):
            hist = events[-h:]
            canon, ent_map = ex137.canonicalize_window(hist, self.v2c, None)
            last_map = ent_map
            if canon in self.s_subj[h]:
                lam = 4.0 * h
                p_s = _norm(self.s_subj[h][canon], 5, p_s, lam)
                p_o = _norm(self.s_obj[h][canon], 5, p_o, lam)
        return p_s, p_o, last_map

    def predict_entity_distribution(
        self,
        events: list[tuple[int, int, int]],
        open_subj: int,
        open_verb: int,
        recent_nouns: list[int],
        mode: str = "H_combined",
        rng: random.Random | None = None,
    ) -> dict[int, float]:
        """Return sparse probability dict {concrete_BPE_tok_id: prob} for the next expected entity."""
        if mode == "D_lexical":
            if open_subj != -1 and open_verb != -1:
                cnt = self.lex_mem.get((open_subj, open_verb))
                if cnt:
                    tot = sum(cnt.values())
                    return {tok: c / tot for tok, c in cnt.most_common(8)}
            return {}

        if mode == "K_verb_only":
            # Recency-based entity selection (entity-blind)
            if not recent_nouns:
                return {}
            scores = defaultdict(float)
            for idx, tok in enumerate(reversed(recent_nouns[-6:])):
                scores[tok] += math.exp(-idx / 2.0)
            tot = sum(scores.values())
            return {t: v / tot for t, v in scores.items()}

        # Build filler table B_t (slot -> tok) and relational memory R_t from current story events
        ent_map_full = {}
        for s, v, o in events:
            if s not in ent_map_full:
                ent_map_full[s] = len(ent_map_full)
            if o not in ent_map_full:
                ent_map_full[o] = len(ent_map_full)
        if open_subj != -1 and open_subj not in ent_map_full:
            ent_map_full[open_subj] = len(ent_map_full)

        # Concrete filler table B_t: slot -> tok
        B_t = {sl: tok for tok, sl in ent_map_full.items()}
        if mode == "I_random_binding" and len(B_t) > 1 and rng is not None:
            slots = list(B_t.keys())
            toks_perm = [B_t[sl] for sl in slots]
            rng.shuffle(toks_perm)
            B_t = dict(zip(slots, toks_perm))

        # Relational memory R_t: for each (s_slot, r_prev) -> list of (o_slot, recency_idx)
        R_t = defaultdict(list)
        for idx, (s, v, o) in enumerate(events):
            R_t[ent_map_full[s]].append((self.v2c.get(v, 0), ent_map_full[o], idx))

        # 1. Relational retrieval score over slots
        rel_scores = defaultdict(float)
        if mode in ("E_relation", "H_combined", "I_random_binding", "J_order_shuffle"):
            if open_subj != -1 and open_subj in ent_map_full:
                s_sl = ent_map_full[open_subj]
                r_q = self.v2c.get(open_verb, -1) if open_verb != -1 else -1
                for r_prev, o_sl, idx in R_t.get(s_sl, []):
                    w = self.rel_pmi[r_q, r_prev] if r_q >= 0 else 1.0
                    # Gentle recency tie-breaker
                    rel_scores[o_sl] += float(w) + 0.05 * (idx + 1) / max(len(events), 1)
            elif events:
                # Fallback: most recent event's participants
                s_last, _, o_last = events[-1]
                rel_scores[ent_map_full[s_last]] += 0.6
                rel_scores[ent_map_full[o_last]] += 0.4

        # 2. Schema memory score over slots
        sch_scores = defaultdict(float)
        if mode in ("F_schema1", "G_schema3", "H_combined", "I_random_binding", "J_order_shuffle"):
            max_h = 1 if mode == "F_schema1" else 3
            p_s, p_o, w_map = self._schema_slot_dist(events, max_h=max_h)
            inv_w = {sl: tok for tok, sl in w_map.items() if sl < 4}
            # If open_verb is active, we're predicting the object slot; otherwise subject slot
            p_target = p_o if (open_subj != -1 and open_verb != -1) else p_s
            for sl, pr in enumerate(p_target[:4]):
                if sl in inv_w and inv_w[sl] in ent_map_full:
                    full_sl = ent_map_full[inv_w[sl]]
                    sch_scores[full_sl] += float(pr)

        # Combine abstract slot scores
        slot_scores = defaultdict(float)
        if mode == "E_relation":
            slot_scores = rel_scores
        elif mode in ("F_schema1", "G_schema3"):
            slot_scores = sch_scores
        else:
            # H_combined / I_random_binding / J_order_shuffle
            all_sl = set(rel_scores.keys()) | set(sch_scores.keys())
            r_tot = sum(rel_scores.values())
            s_tot = sum(sch_scores.values())
            for sl in all_sl:
                rp = rel_scores[sl] / r_tot if r_tot > 0 else 0.0
                sp = sch_scores[sl] / s_tot if s_tot > 0 else 0.0
                slot_scores[sl] = 0.65 * rp + 0.35 * sp

        if not slot_scores:
            return {}

        # Project abstract slot distribution through filler table B_t -> concrete BPE tokens!
        tok_probs = defaultdict(float)
        tot = sum(slot_scores.values())
        for sl, sc in slot_scores.items():
            if sl in B_t:
                tok_probs[B_t[sl]] += sc / tot
        return dict(tok_probs)


@torch.no_grad()
def evaluate_direct_bpe_binding(
    sys_mem: ThreeMemorySystem,
    mode: str,
    dv_prefixes: np.ndarray,
    dv_lp_base: torch.Tensor,
    dv_tgt: torch.Tensor,
    ev_prefixes: np.ndarray,
    ev_lp_base: torch.Tensor,
    ev_tgt: torch.Tensor,
    ev_is_rep: np.ndarray,
    tok_meta: tuple,
    device: torch.device,
):
    """Project sparse bound-entity distribution directly into frozen ex135a BPE logits (1 scalar beta tuned on dev)."""
    rng = random.Random(138)

    def _build_log_bonus(prefixes):
        n = len(prefixes)
        # Store sparse (row_idx, tok_id, prob) for fast GPU scatter
        rows, cols, vals = [], [], []
        active = 0
        for i in range(n):
            evs, o_s, o_v, rec = extract_clean_events_from_tokens(prefixes[i], tok_meta, causal_drop_last=True)
            dist = sys_mem.predict_entity_distribution(evs, o_s, o_v, rec, mode=mode, rng=rng)
            if dist:
                active += 1
                for tok, pr in dist.items():
                    if 0 < tok < sys_mem.vocab_size:
                        rows.append(i)
                        cols.append(tok)
                        vals.append(math.log(pr + 0.05) - math.log(0.05))
        return rows, cols, vals, active / max(n, 1)

    dv_r, dv_c, dv_v, _ = _build_log_bonus(dv_prefixes)
    ev_r, ev_c, ev_v, ev_cov = _build_log_bonus(ev_prefixes)

    # Tune scalar beta on dev
    betas = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
    dv_bonus = torch.zeros_like(dv_lp_base, dtype=torch.float32)
    if dv_r:
        dv_bonus[torch.tensor(dv_r, device=device), torch.tensor(dv_c, device=device)] = torch.tensor(dv_v, device=device)

    best_dv = 1e9
    best_beta = 0.0
    for beta in betas:
        logits = dv_lp_base.float() + beta * dv_bonus
        logits[:, 0] = -1e9
        lp = F.log_softmax(logits, dim=-1)
        nll = -lp[torch.arange(len(dv_tgt), device=device), dv_tgt]
        bits = float(nll.mean().item() / math.log(2.0))
        if bits < best_dv:
            best_dv = bits
            best_beta = beta

    # Evaluate on ev
    ev_bonus = torch.zeros_like(ev_lp_base, dtype=torch.float32)
    if ev_r:
        ev_bonus[torch.tensor(ev_r, device=device), torch.tensor(ev_c, device=device)] = torch.tensor(ev_v, device=device)

    ev_bits = np.empty(len(ev_tgt), dtype=np.float32)
    top1 = 0
    top32 = 0
    for s in range(0, len(ev_tgt), 4096):
        e = min(len(ev_tgt), s + 4096)
        logits = ev_lp_base[s:e].float() + best_beta * ev_bonus[s:e]
        logits[:, 0] = -1e9
        lp = F.log_softmax(logits, dim=-1)
        tgt = ev_tgt[s:e]
        nll = -lp[torch.arange(e - s, device=device), tgt]
        ev_bits[s:e] = (nll / math.log(2.0)).cpu().numpy()
        top1 += int((logits.argmax(dim=-1) == tgt).sum().item())
        top32 += int((torch.topk(logits, 32, dim=-1).indices == tgt.unsqueeze(1)).any(dim=1).sum().item())

    # Returning-entity tokens: tokens that are both repeated (is_rep) AND CCG noun (cat==0)
    ccg_cat = tok_meta[2]
    ev_tgt_np = ev_tgt.cpu().numpy()
    is_ret_ent = ev_is_rep.astype(bool) & (ccg_cat[ev_tgt_np] == 0)

    return {
        "beta": best_beta,
        "coverage": ev_cov,
        "bits": float(ev_bits.mean()),
        "top1": top1 / len(ev_tgt),
        "top32": top32 / len(ev_tgt),
        "ret_ent_bits": float(ev_bits[is_ret_ent].mean()) if is_ret_ent.any() else None,
        "n_ret_ent": int(is_ret_ent.sum()),
    }


def run_counterfactual_fixtures(
    sys_mem: ThreeMemorySystem,
    sys_shuf: ThreeMemorySystem,
    tokenizer: BPECodec,
    tok_meta: tuple,
):
    """Run 24 independent counterbalanced families on Fixture 1 (binding reversal) & Fixture 2 (relation interference)."""
    names = [
        ("Lily", "Ben"), ("Tom", "Anna"), ("Bob", "Jane"), ("Sam", "Mia"),
        ("Max", "Lucy"), ("Jack", "Emma"), ("Leo", "Sara"), ("Tim", "Amy"),
    ]
    objects = [
        ("boat", "kite"), ("ball", "doll"), ("book", "hat"), ("cup", "box"),
        ("ring", "key"), ("pen", "bag"), ("shoe", "coat"), ("toy", "car"),
        ("drum", "bell"), ("duck", "bear"), ("cake", "pie"), ("fish", "bird"),
    ]
    # 24 pairs combining name pairs x object pairs
    families = [(names[i % len(names)], objects[i % len(objects)]) for i in range(24)]

    def _score_fixture(kind: str, mode: str, mem: ThreeMemorySystem):
        rng = random.Random(138)
        d_binds = []
        both_correct = 0
        equiv_matches = 0
        for (n1, n2), (o1, o2) in families:
            if kind == "reversal":
                pA = f"{n1} lost her {o1}. {n2} lost his {o2}. {n1} and {n2} searched together. {n1} finally found her "
                pB = f"{n1} lost her {o2}. {n2} lost his {o1}. {n1} and {n2} searched together. {n1} finally found her "
            else:  # relation_interference (same actor, two relations: lost vs painted)
                pA = f"{n1} lost her {o1}. {n1} painted her {o2}. {n2} helped her search. {n1} finally found her "
                pB = f"{n1} lost her {o2}. {n1} painted her {o1}. {n2} helped her search. {n1} finally found her "

            t_o1 = int(tokenizer.encode_text(" " + o1)[0])
            t_o2 = int(tokenizer.encode_text(" " + o2)[0])

            evsA, osA, ovA, recA = extract_clean_events_from_tokens(tokenizer.encode_text(pA), tok_meta, causal_drop_last=False)
            evsB, osB, ovB, recB = extract_clean_events_from_tokens(tokenizer.encode_text(pB), tok_meta, causal_drop_last=False)

            distA = mem.predict_entity_distribution(evsA, osA, ovA, recA, mode=mode, rng=rng)
            distB = mem.predict_entity_distribution(evsB, osB, ovB, recB, mode=mode, rng=rng)

            pA1, pA2 = distA.get(t_o1, 0.0) + 1e-4, distA.get(t_o2, 0.0) + 1e-4
            pB1, pB2 = distB.get(t_o1, 0.0) + 1e-4, distB.get(t_o2, 0.0) + 1e-4

            d_bind = 0.5 * (math.log2(pA1 / pA2) + math.log2(pB2 / pB1))
            d_binds.append(d_bind)
            if pA1 > pA2 and pB2 > pB1:
                both_correct += 1
            # Rebinding equivariance: P_A(o1) == P_B(o2) and P_A(o2) == P_B(o1)
            if abs(pA1 - pB2) < 1e-4 and abs(pA2 - pB1) < 1e-4:
                equiv_matches += 1

        return {
            "both_world_acc": both_correct / len(families),
            "mean_D_bind": float(np.mean(d_binds)),
            "median_D_bind": float(np.median(d_binds)),
            "equivariance_rate": equiv_matches / len(families),
        }

    out = {}
    for kind in ("reversal", "relation_interference"):
        out[kind] = {}
        for mode in ("D_lexical", "K_verb_only", "E_relation", "F_schema1", "G_schema3", "H_combined", "I_random_binding", "J_order_shuffle"):
            mem = sys_shuf if mode == "J_order_shuffle" else sys_mem
            out[kind][mode] = _score_fixture(kind, mode, mem)
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ex138] device={device}")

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

    # 1. Extract clean construction events (function words filtered out!)
    compile_stories, _, _, _ = ex135_study.load_splits()
    comp_events = []
    for s in compile_stories:
        evs, _, _, _ = extract_clean_events_from_tokens(tokenizer.encode_text(s), tok_meta, causal_drop_last=False)
        comp_events.append(evs)
    n_ev = sum(len(e) for e in comp_events)
    print(f"[ex138] Extracted {n_ev} clean construction events from {len(compile_stories)} stories (stop-predicates filtered)")

    # Cluster clean predicates
    verb_counts = Counter(e[1] for evs in comp_events for e in evs)
    verb_ids = sorted(verb_counts.keys())
    v_labels, _ = ex137.kmeans_cosine(sem_emb[verb_ids].astype(np.float64), N_VERB_CLUSTERS, seed=138)
    v2c = {vid: int(lbl) for vid, lbl in zip(verb_ids, v_labels)}

    # Fit 3-memory system + order-shuffled control
    sys_mem = ThreeMemorySystem(v2c, sem_emb, len(terms))
    sys_mem.fit(comp_events)

    rng = random.Random(138)
    comp_shuf = []
    for evs in comp_events:
        cp = list(evs)
        rng.shuffle(cp)
        comp_shuf.append(cp)
    sys_shuf = ThreeMemorySystem(v2c, sem_emb, len(terms))
    sys_shuf.fit(comp_shuf)

    # 2. Build frozen ex135a baseline
    base_res, _, dv_lp_base, ev_lp_base, _, dv_tgt, ev_tgt = ex136.build_oof_ex135a_baseline(cache, e_norm, device)
    ccg_cat = tok_meta[2]
    ev_tgt_np = ev_tgt.cpu().numpy()
    is_ret_ent = cache["ev"]["is_rep"].astype(bool) & (ccg_cat[ev_tgt_np] == 0)
    base_ret_bits = float(base_res["ev_bits_arr"][is_ret_ent].mean())

    # 3. Stage 1: Direct BPE binding projection on held-out TinyStories
    print(f"\n=== Stage 1: Held-Out TinyStories BPE Direct Binding Projection (n_ret_ent={is_ret_ent.sum()}) ===")
    print(f"{'Arm':<18} {'Bits':>7} {'Delta':>8} {'RetEntB':>8} {'RetDelta':>9} {'Top1':>7} {'Cov':>7} {'beta'}")
    print("-" * 78)
    print(f"{'A_base':<18} {base_res['bits']:7.4f} {0.0:+8.4f} {base_ret_bits:8.4f} {0.0:+9.4f} {base_res['top1']*100:6.2f}% {'-':>7}  -")

    bpe_res = {"A_base": {"bits": base_res["bits"], "delta": 0.0, "ret_ent_bits": base_ret_bits, "top1": base_res["top1"]}}
    for mode in ("D_lexical", "K_verb_only", "E_relation", "F_schema1", "G_schema3", "H_combined", "I_random_binding", "J_order_shuffle"):
        mem = sys_shuf if mode == "J_order_shuffle" else sys_mem
        r = evaluate_direct_bpe_binding(
            mem, mode,
            cache["dv"]["prefixes"], dv_lp_base, dv_tgt,
            cache["ev"]["prefixes"], ev_lp_base, ev_tgt,
            cache["ev"]["is_rep"], tok_meta, device,
        )
        delta = r["bits"] - base_res["bits"]
        rdelta = r["ret_ent_bits"] - base_ret_bits
        r["delta"] = delta
        r["ret_delta"] = rdelta
        bpe_res[mode] = r
        print(f"{mode:<18} {r['bits']:7.4f} {delta:+8.4f} {r['ret_ent_bits']:8.4f} {rdelta:+9.4f} {r['top1']*100:6.2f}% {r['coverage']*100:6.1f}%  {r['beta']}")

    # 4. Stage 2: Counterfactual Binding-Reversal & Relation-Interference Fixtures
    cf_res = run_counterfactual_fixtures(sys_mem, sys_shuf, tokenizer, tok_meta)
    for kind in ("reversal", "relation_interference"):
        print(f"\n=== Stage 2 Fixture: {kind} (24 counterbalanced families) ===")
        print(f"{'Arm':<18} {'BothAcc':>8} {'Mean D_bind':>12} {'Med D_bind':>11} {'Equiv':>7}")
        print("-" * 60)
        for mode, r in cf_res[kind].items():
            print(f"{mode:<18} {r['both_world_acc']*100:7.1f}% {r['mean_D_bind']:+11.3f}b {r['median_D_bind']:+10.3f}b {r['equivariance_rate']*100:6.1f}%")

    summary = {
        "n_clean_events": n_ev,
        "bpe_eval": bpe_res,
        "counterfactuals": cf_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"\n[ex138] Saved results.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
