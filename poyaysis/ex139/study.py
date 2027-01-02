"""ex139 (entropy-rec-9s82): Entropy-gated recursive secondary sub-schema lookup on TinyStories.

Outer processor (A_no_rec): Frozen ex138 H_combined (3.6370 returning-entity bits, 4.4708 overall bits).
Secondary recursive lookup: Compiled 2-hop relational chain in R_t (slot_0 -> slot_1 -> slot_2),
weighted by construction-compiled 2-hop compatibility + indirect entity-chain recall.

Arms (all zero-gradient, thresholds tuned on dev, evaluated causally on held-out eval):
  A_no_rec          : Outer H_combined only (0% recursion)
  B_always_rec      : Unconditional 2-hop recursive lookup on all eligible positions
  C_entropy_rec     : Slot-entropy gated (H_slot > tau, tuned on dev quantiles)
  C2_entropy_sup    : Entropy + structural support gate (H_slot > tau & two_hop_support > 0)
  D_random_rec      : Random trigger at exact same rate as C_entropy_rec (avg over 32 seeds)
  E_low_entropy_rec : Inverted gate (lowest-entropy eligible positions at same rate)
  H_shuffle_path    : High slot entropy + shuffled 2-hop chain weights
  Oracle_VoC        : Evaluation-only upper bound selecting top beneficial lookups at C's rate

Also evaluates:
  - Value of Computation V_t = log2(p_rec(y_t) / p_outer(y_t)) stratified by entropy quartiles.
  - 24-family Two-Hop Counterfactual Fixture ("Lily owned a red box. The box held a boat. ...").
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
EX138_DIR = ROOT / "poyaysis" / "ex138"
OUT_DIR = ROOT / "poyaysis" / "ex139"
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
ex136 = _load_mod("ex136_study", EX136_DIR / "study.py")
ex137 = _load_mod("ex137_study", EX137_DIR / "study.py")
ex138 = _load_mod("ex138_study", EX138_DIR / "study.py")

N_VERB_CLUSTERS = ex138.N_VERB_CLUSTERS


class RecursiveThreeMemory:
    """Wraps ex138 ThreeMemorySystem with a construction-compiled 2-hop recursive lookup."""

    def __init__(self, base_mem: ex138.ThreeMemorySystem, seed: int = 139):
        self.base = base_mem
        self.v2c = base_mem.v2c
        self.vocab_size = base_mem.vocab_size

        # 2-hop chain compatibility: C2[r1, r2] = PMI that (A, r1, B) and (B, r2, C) predicts C returning!
        self.hop2_counts = np.ones((N_VERB_CLUSTERS, N_VERB_CLUSTERS), dtype=np.float64) * 0.5
        self.hop2_pmi = np.ones((N_VERB_CLUSTERS, N_VERB_CLUSTERS), dtype=np.float64)
        self.hop2_pmi_shuf = np.ones((N_VERB_CLUSTERS, N_VERB_CLUSTERS), dtype=np.float64)
        self.seed = seed

    def fit_two_hop(self, story_events: list[list[tuple[int, int, int]]]):
        """Compile 2-hop chain weights strictly from construction stories."""
        for evs in story_events:
            # Track directed edges s -> (r, o) seen so far
            adj = defaultdict(list)
            for idx, (s, v, o) in enumerate(evs):
                rc = self.v2c.get(v, 0)
                # Check if any 2-hop path s -> m -> o already existed before idx!
                for r1, m in adj.get(s, []):
                    for r2, target in adj.get(m, []):
                        if target == o:
                            self.hop2_counts[r1, r2] += 1.0
                adj[s].append((rc, o))

        p = self.hop2_counts / self.hop2_counts.sum()
        p1 = p.sum(axis=1, keepdims=True)
        p2 = p.sum(axis=0, keepdims=True)
        self.hop2_pmi = np.maximum(np.log2(np.maximum(p, 1e-12) / np.maximum(p1 * p2, 1e-12)), 0.0) + 0.5

        rng = np.random.RandomState(self.seed)
        flat = self.hop2_pmi.flatten().copy()
        rng.shuffle(flat)
        self.hop2_pmi_shuf = flat.reshape(self.hop2_pmi.shape)

    def query_outer_and_recursive(
        self,
        events: list[tuple[int, int, int]],
        open_subj: int,
        open_verb: int,
        recent_nouns: list[int],
        shuffle_path: bool = False,
    ):
        """Return (outer_dist, rec_dist, H_slot, has_two_hop_support)."""
        outer_dist = self.base.predict_entity_distribution(
            events, open_subj, open_verb, recent_nouns, mode="H_combined"
        )
        if not outer_dist:
            return {}, {}, 0.0, False

        # Compute slot entropy H_slot of outer_dist
        probs = np.array(list(outer_dist.values()), dtype=np.float64)
        probs = probs / max(probs.sum(), 1e-12)
        H_slot = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))

        # Build 2-hop recursive lookup over current story's relational graph R_t:
        # From active anchor (open_subj, or last event's subj/obj), traverse 2 hops: anchor -r1-> mid -r2-> leaf
        adj = defaultdict(list)
        for s, v, o in events:
            adj[s].append((self.v2c.get(v, 0), o))
            # Undirected/reverse bridge for container/co-participant chains ("box held boat")
            adj[o].append((self.v2c.get(v, 0), s))

        anchors = []
        if open_subj != -1:
            anchors.append(open_subj)
        elif events:
            anchors.append(events[-1][0])
            anchors.append(events[-1][2])

        pmi_mat = self.hop2_pmi_shuf if shuffle_path else self.hop2_pmi
        hop2_scores = defaultdict(float)
        for anc in anchors:
            for r1, mid in adj.get(anc, []):
                if mid == anc:
                    continue
                for r2, leaf in adj.get(mid, []):
                    if leaf == anc or leaf == mid:
                        continue
                    hop2_scores[leaf] += float(pmi_mat[r1, r2])

        has_support = len(hop2_scores) > 0
        if not has_support:
            return outer_dist, outer_dist, H_slot, False

        # Normalize 2-hop distribution and blend with outer_dist (recursive refinement)
        h_tot = sum(hop2_scores.values())
        rec_dist = defaultdict(float)
        for tok, pr in outer_dist.items():
            rec_dist[tok] += 0.55 * pr
        for tok, sc in hop2_scores.items():
            rec_dist[tok] += 0.45 * (sc / h_tot)
        r_tot = sum(rec_dist.values())
        rec_dist = {t: v / r_tot for t, v in rec_dist.items()}
        return outer_dist, rec_dist, H_slot, True


@torch.no_grad()
def precompute_outer_and_rec_nll(
    rmem: RecursiveThreeMemory,
    prefixes: np.ndarray,
    lp_base: torch.Tensor,
    tgt: torch.Tensor,
    tok_meta: tuple,
    device: torch.device,
    beta: float = 0.2,
    shuffle_path: bool = False,
):
    """Compute per-token NLL (bits) for outer H_combined and recursive 2-hop, plus H_slot and support."""
    n = len(prefixes)
    H_slots = np.zeros(n, dtype=np.float32)
    has_sup = np.zeros(n, dtype=np.bool_)
    eligible = np.zeros(n, dtype=np.bool_)

    out_r, out_c, out_v = [], [], []
    rec_r, rec_c, rec_v = [], [], []

    for i in range(n):
        evs, os, ov, rec = ex138.extract_clean_events_from_tokens(prefixes[i], tok_meta, causal_drop_last=True)
        o_dist, r_dist, h_s, sup = rmem.query_outer_and_recursive(evs, os, ov, rec, shuffle_path=shuffle_path)
        if o_dist:
            eligible[i] = True
            H_slots[i] = h_s
            has_sup[i] = sup
            for tok, pr in o_dist.items():
                if 0 < tok < rmem.vocab_size:
                    out_r.append(i)
                    out_c.append(tok)
                    out_v.append(math.log(pr + 0.05) - math.log(0.05))
            for tok, pr in r_dist.items():
                if 0 < tok < rmem.vocab_size:
                    rec_r.append(i)
                    rec_c.append(tok)
                    rec_v.append(math.log(pr + 0.05) - math.log(0.05))

    def _eval_sparse(rows, cols, vals):
        bonus = torch.zeros_like(lp_base, dtype=torch.float32)
        if rows:
            bonus[torch.tensor(rows, device=device), torch.tensor(cols, device=device)] = torch.tensor(vals, device=device)
        bits_arr = np.empty(n, dtype=np.float32)
        for s in range(0, n, 4096):
            e = min(n, s + 4096)
            logits = lp_base[s:e].float() + beta * bonus[s:e]
            logits[:, 0] = -1e9
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp[torch.arange(e - s, device=device), tgt[s:e]]
            bits_arr[s:e] = (nll / math.log(2.0)).cpu().numpy()
        return bits_arr

    outer_bits = _eval_sparse(out_r, out_c, out_v)
    rec_bits = _eval_sparse(rec_r, rec_c, rec_v)
    return outer_bits, rec_bits, H_slots, has_sup, eligible


def run_two_hop_counterfactuals(rmem: RecursiveThreeMemory, tokenizer: BPECodec, tok_meta: tuple):
    """24-family Two-Hop Counterfactual Fixture: Lily owned a red box. The box held a boat. ..."""
    names = [
        ("Lily", "Ben"), ("Tom", "Anna"), ("Bob", "Jane"), ("Sam", "Mia"),
        ("Max", "Lucy"), ("Jack", "Emma"), ("Leo", "Sara"), ("Tim", "Amy"),
    ]
    containers = [("box", "bag"), ("basket", "bucket"), ("jar", "cup")]
    objects = [
        ("boat", "kite"), ("ball", "doll"), ("book", "hat"), ("ring", "key"),
        ("pen", "toy"), ("shoe", "coat"), ("drum", "bell"), ("duck", "bear"),
    ]
    families = [(names[i % len(names)], containers[i % len(containers)], objects[i % len(objects)]) for i in range(24)]

    results = {}
    for cond in ("two_hop", "missing_bridge"):
        outer_acc, rec_acc = 0, 0
        outer_d, rec_d = [], []
        rec_h_list = []
        for (n1, n2), (c1, c2), (o1, o2) in families:
            if cond == "two_hop":
                pA = f"{n1} owned a {c1}. The {c1} held a {o1}. {n2} owned a {c2}. The {c2} held a {o2}. {n1} reached inside and took out the "
                pB = f"{n1} owned a {c1}. The {c1} held a {o2}. {n2} owned a {c2}. The {c2} held a {o1}. {n1} reached inside and took out the "
            else:
                pA = f"{n1} owned a {c1}. {n2} owned a {c2}. {n1} reached inside and took out the "
                pB = f"{n1} owned a {c1}. {n2} owned a {c2}. {n1} reached inside and took out the "

            t_o1 = int(tokenizer.encode_text(" " + o1)[0])
            t_o2 = int(tokenizer.encode_text(" " + o2)[0])

            evsA, osA, ovA, recA = ex138.extract_clean_events_from_tokens(tokenizer.encode_text(pA), tok_meta, causal_drop_last=False)
            evsB, osB, ovB, recB = ex138.extract_clean_events_from_tokens(tokenizer.encode_text(pB), tok_meta, causal_drop_last=False)

            oA, rA, hA, _ = rmem.query_outer_and_recursive(evsA, osA, ovA, recA)
            oB, rB, hB, _ = rmem.query_outer_and_recursive(evsB, osB, ovB, recB)
            rec_h_list.append(hA)

            def _margin(dA, dB):
                pA1, pA2 = dA.get(t_o1, 0.0) + 1e-4, dA.get(t_o2, 0.0) + 1e-4
                pB1, pB2 = dB.get(t_o1, 0.0) + 1e-4, dB.get(t_o2, 0.0) + 1e-4
                return 0.5 * (math.log2(pA1 / pA2) + math.log2(pB2 / pB1)), (pA1 > pA2 and pB2 > pB1)

            dm_o, ok_o = _margin(oA, oB)
            dm_r, ok_r = _margin(rA, rB)
            outer_d.append(dm_o)
            rec_d.append(dm_r)
            if ok_o:
                outer_acc += 1
            if ok_r:
                rec_acc += 1

        results[cond] = {
            "outer_both_acc": outer_acc / len(families),
            "outer_mean_D_bind": float(np.mean(outer_d)),
            "rec_both_acc": rec_acc / len(families),
            "rec_mean_D_bind": float(np.mean(rec_d)),
            "mean_H_slot": float(np.mean(rec_h_list)),
        }
    return results


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ex139] device={device}")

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

    # 1. Fit ex138 ThreeMemorySystem + 2-hop recursive lookup on 2,000 construction stories
    compile_stories, _, _, _ = ex135_study.load_splits()
    comp_events = [
        ex138.extract_clean_events_from_tokens(tokenizer.encode_text(s), tok_meta, causal_drop_last=False)[0]
        for s in compile_stories
    ]
    verb_counts = Counter(e[1] for evs in comp_events for e in evs)
    verb_ids = sorted(verb_counts.keys())
    v_labels, _ = ex137.kmeans_cosine(sem_emb[verb_ids].astype(np.float64), N_VERB_CLUSTERS, seed=138)
    v2c = {vid: int(lbl) for vid, lbl in zip(verb_ids, v_labels)}

    base_mem = ex138.ThreeMemorySystem(v2c, sem_emb, len(terms))
    base_mem.fit(comp_events)
    rmem = RecursiveThreeMemory(base_mem, seed=139)
    rmem.fit_two_hop(comp_events)

    # 2. Build frozen ex135a baseline
    _, _, dv_lp_base, ev_lp_base, _, dv_tgt, ev_tgt = ex136.build_oof_ex135a_baseline(cache, e_norm, device)

    # 3. Precompute outer (H_combined, beta=0.2) and recursive 2-hop per-token bits on dv and ev
    dv_out, dv_rec, dv_H, dv_sup, dv_el = precompute_outer_and_rec_nll(
        rmem, cache["dv"]["prefixes"], dv_lp_base, dv_tgt, tok_meta, device, beta=0.2, shuffle_path=False
    )
    ev_out, ev_rec, ev_H, ev_sup, ev_el = precompute_outer_and_rec_nll(
        rmem, cache["ev"]["prefixes"], ev_lp_base, ev_tgt, tok_meta, device, beta=0.2, shuffle_path=False
    )
    _, ev_rec_shuf, _, _, _ = precompute_outer_and_rec_nll(
        rmem, cache["ev"]["prefixes"], ev_lp_base, ev_tgt, tok_meta, device, beta=0.2, shuffle_path=True
    )

    ccg_cat = tok_meta[2]
    ev_tgt_np = ev_tgt.cpu().numpy()
    is_ret_ent = cache["ev"]["is_rep"].astype(bool) & (ccg_cat[ev_tgt_np] == 0)

    # Tune entropy quantile threshold tau on dev (over trigger rates 10%, 25%, 50%, 75%)
    dv_el_H = dv_H[dv_el]
    best_tau = 0.0
    best_dv_bits = float(dv_out.mean())
    best_q = 0.5
    for rate in (0.10, 0.25, 0.50, 0.75):
        tau = float(np.quantile(dv_el_H, 1.0 - rate))
        mask = dv_el & (dv_H >= tau)
        b = float(np.where(mask, dv_rec, dv_out).mean())
        if b < best_dv_bits:
            best_dv_bits = b
            best_tau = tau
            best_q = rate

    # Evaluate gates on held-out eval
    mask_c = ev_el & (ev_H >= best_tau)
    mask_c2 = ev_el & (ev_H >= best_tau) & ev_sup
    realized_rate = float(mask_c.mean())
    n_trig = int(mask_c.sum())

    # E_low_entropy_rec: lowest-entropy eligible positions at exact same count n_trig
    el_idx = np.where(ev_el)[0]
    low_order = el_idx[np.argsort(ev_H[el_idx])]
    mask_e = np.zeros(len(ev_out), dtype=np.bool_)
    mask_e[low_order[:n_trig]] = True

    # D_random_rec: average over 32 random masks of size n_trig within eligible positions
    rng = np.random.RandomState(139)
    rand_all, rand_ret = [], []
    for _ in range(32):
        pick = rng.choice(el_idx, size=min(n_trig, len(el_idx)), replace=False)
        m_r = np.zeros(len(ev_out), dtype=np.bool_)
        m_r[pick] = True
        arr = np.where(m_r, ev_rec, ev_out)
        rand_all.append(float(arr.mean()))
        rand_ret.append(float(arr[is_ret_ent].mean()))

    # Oracle Value of Computation at exact same count n_trig
    voc = ev_out - ev_rec  # positive = recursive lookup saved bits!
    top_voc_idx = el_idx[np.argsort(-voc[el_idx])[:n_trig]]
    mask_oracle = np.zeros(len(ev_out), dtype=np.bool_)
    mask_oracle[top_voc_idx] = True

    def _eval_mask(mask, rec_arr):
        arr = np.where(mask, rec_arr, ev_out)
        trig = float(mask.mean())
        return {
            "bits": float(arr.mean()),
            "delta": float(arr.mean() - ev_out.mean()),
            "ret_ent_bits": float(arr[is_ret_ent].mean()),
            "ret_delta": float(arr[is_ret_ent].mean() - ev_out[is_ret_ent].mean()),
            "trigger_rate": trig,
        }

    arms = {
        "A_no_rec": _eval_mask(np.zeros(len(ev_out), dtype=np.bool_), ev_rec),
        "B_always_rec": _eval_mask(ev_el, ev_rec),
        "C_entropy_rec": _eval_mask(mask_c, ev_rec),
        "C2_entropy_sup": _eval_mask(mask_c2, ev_rec),
        "D_random_rec": {
            "bits": float(np.mean(rand_all)),
            "delta": float(np.mean(rand_all) - ev_out.mean()),
            "ret_ent_bits": float(np.mean(rand_ret)),
            "ret_delta": float(np.mean(rand_ret) - ev_out[is_ret_ent].mean()),
            "trigger_rate": realized_rate,
        },
        "E_low_entropy_rec": _eval_mask(mask_e, ev_rec),
        "H_shuffle_path": _eval_mask(mask_c, ev_rec_shuf),
        "Oracle_VoC": _eval_mask(mask_oracle, ev_rec),
    }

    print(f"\n=== Stage 1: Entropy-Gated Recursive 2-Hop Lookup (dev-tuned tau={best_tau:.3f}, target_q={best_q:.2f}) ===")
    print(f"{'Arm':<18} {'Bits':>7} {'Delta':>8} {'RetEntB':>8} {'RetDelta':>9} {'TrigRate':>9}")
    print("-" * 66)
    for name, r in arms.items():
        print(f"{name:<18} {r['bits']:7.4f} {r['delta']:+8.4f} {r['ret_ent_bits']:8.4f} {r['ret_delta']:+9.4f} {r['trigger_rate']*100:8.1f}%")

    # Value of Computation by entropy quartiles (on returning-entity eligible tokens!)
    ret_el = is_ret_ent & ev_el
    qs = np.quantile(ev_H[ret_el], [0.0, 0.25, 0.50, 0.75, 1.0])
    voc_quartiles = []
    print("\n=== Value of Computation V_t = outer_bits - rec_bits (Returning-Entity Eligible Tokens) ===")
    print(f"{'Quartile':<12} {'H_range':<16} {'Mean V_t':>10} {'Benef%':>8} {'Harm%':>8} {'2HopSup%':>9}")
    print("-" * 68)
    for q in range(4):
        lo, hi = qs[q], qs[q + 1]
        m = ret_el & (ev_H >= lo) & (ev_H <= hi if q == 3 else ev_H < hi)
        vt = voc[m]
        row = {
            "quartile": q + 1,
            "h_lo": round(float(lo), 3),
            "h_hi": round(float(hi), 3),
            "mean_voc": float(vt.mean()),
            "benef_pct": float((vt > 1e-5).mean()),
            "harm_pct": float((vt < -1e-5).mean()),
            "sup_pct": float(ev_sup[m].mean()),
        }
        voc_quartiles.append(row)
        print(f"Q{q+1:<11} [{lo:.2f}, {hi:.2f}]   {row['mean_voc']:+10.5f} {row['benef_pct']*100:7.1f}% {row['harm_pct']*100:7.1f}% {row['sup_pct']*100:8.1f}%")

    # Stage 2: Two-Hop Counterfactual Fixture
    cf2 = run_two_hop_counterfactuals(rmem, tokenizer, tok_meta)
    print("\n=== Stage 2: Two-Hop Counterfactual Fixture (24 families) ===")
    for cond, r in cf2.items():
        print(f"  {cond:<16} | Outer: acc={r['outer_both_acc']*100:5.1f}% D={r['outer_mean_D_bind']:+6.3f}b | "
              f"2-Hop Rec: acc={r['rec_both_acc']*100:5.1f}% D={r['rec_mean_D_bind']:+6.3f}b | H_slot={r['mean_H_slot']:.2f}")

    summary = {
        "dev_tau": best_tau,
        "dev_target_q": best_q,
        "arms": arms,
        "voc_quartiles": voc_quartiles,
        "two_hop_counterfactuals": cf2,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"\n[ex139] Saved results.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
