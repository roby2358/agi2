"""ex129b: Codebook-Similarity Decoding for Live Multi-Hop Associative Chaining on Whitman.

Instead of passing live D27 associative reads through a static corpus-fitted
ridge Coda (which averaged passage-specific bindings to zero in ex129a), this
sub-experiment decodes each hop r^(k) directly against the D27 codebook
(r^(k) @ id_codes.T) with retrieval-strength and content-permission gating.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

WHITMAN_DIR = Path("/work/whitman")
sys.path.insert(0, str(WHITMAN_DIR))

from compiler import MODEL as WHITMAN_WEIGHTS, encode, split
from model import Model, WINDOW, combine, routes

CORPUS = Path("/work/agi2/samples/whitman.txt")
OUT_DIR = Path(__file__).resolve().parent


def write_pdelta(mat, key, val, beta=0.75):
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def prod_raw_logits(model, prefix):
    """Production Whitman raw logits before copy_score / routing / Invention."""
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = model.logp.copy()
    for k, token in enumerate(x[::-1][: len(model.lags)]):
        score += model.lags[k][token] / (k + 1)
    score += model.forward.score(x)
    score += model.deep.score(x)
    return score


def score_with_chain(model, prefix, raw_score, chain_logits):
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = raw_score.copy()
    pre_probs = np.exp(score - score.max())
    pre_probs /= pre_probs.sum()
    c_t = float(pre_probs[model.forward.content_mask].sum())
    score += model.forward.copy_score(x, pre_probs)
    if chain_logits is not None and c_t >= model.forward.content_gate:
        score += chain_logits
    base = np.exp(score - score.max())
    base /= base.sum()
    ptr = model.pointer(x)
    ev = np.zeros(len(score), dtype=np.float64)
    reads = np.array([ptr, *routes(x, 1, len(score)), *routes(x, 2, len(score)), ev])
    routed = combine(base, reads, model.routed)
    return model.invention.apply(prefix, base, routed)


def multi_hop_codebook_scores(codes, content_mask, prefix, tau=0.25):
    """Compute per-hop codebook-similarity scores s^(1), s^(2), s^(3) over prefix content tokens."""
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    known = x[x != 0]
    n_vocab = len(codes)
    zeros = np.zeros(n_vocab, dtype=np.float64)
    if len(known) < 2:
        return zeros, zeros, zeros

    ck = known[content_mask[known]][-64:]
    if len(ck) < 2:
        return zeros, zeros, zeros

    dim = codes.shape[1]
    mat = np.zeros((dim, dim), dtype=np.float64)
    for u_id, v_id in zip(ck[:-1], ck[1:]):
        if u_id != v_id:
            write_pdelta(mat, codes[u_id], codes[v_id], beta=0.75)

    uniq_c = np.unique(ck)
    sub_codes = codes[uniq_c]

    q = codes[ck[-1]]
    hop_scores = []
    for _ in range(3):
        r = mat @ q
        nrm = float(np.linalg.norm(r))
        s_vec = np.zeros(n_vocab, dtype=np.float64)
        if nrm > 1e-6:
            sims = sub_codes @ r
            pos = np.maximum(0.0, sims - tau)
            s_vec[uniq_c] = pos
            q = r / nrm
        else:
            q = np.zeros(dim, dtype=np.float64)
        hop_scores.append(s_vec)
    return hop_scores[0], hop_scores[1], hop_scores[2]


def eval_split(model, rows, codes, content_mask, weights_tuple, tau=0.25, max_targets=None):
    """Evaluate production Whitman + weighted (w1, w2, w3) multi-hop codebook-similarity decode."""
    w1, w2, w3 = weights_tuple
    use_chain = (w1 != 0.0) or (w2 != 0.0) or (w3 != 0.0)
    totals = np.zeros((3, 4), dtype=np.float64)
    counts = np.zeros(3, dtype=int)
    n_seen = 0

    for row in rows:
        for i in range(1, len(row)):
            if row[i] == 0:
                continue
            prefix = row[max(0, i - WINDOW) : i]
            target = int(row[i])
            raw = prod_raw_logits(model, prefix)
            if use_chain:
                s1, s2, s3 = multi_hop_codebook_scores(codes, content_mask, prefix, tau=tau)
                c_log = w1 * s1 + w2 * s2 + w3 * s3
            else:
                c_log = None
            p = score_with_chain(model, prefix, raw, c_log)
            rep = target in prefix
            g = [0, 1 if rep else 2]
            counts[g] += 1
            cond = p[target] / max(1.0 - p[np.unique(prefix)].sum(), 1e-12) if not rep else p[target]
            totals[g] += [
                -np.log2(max(p[target], 1e-15)),
                p.argmax() == target,
                (p > p[target]).sum() < 32,
                -np.log2(max(cond, 1e-15)),
            ]
            n_seen += 1
            if max_targets is not None and n_seen >= max_targets:
                break
        if max_targets is not None and n_seen >= max_targets:
            break

    a = totals[0] / counts[0]
    r = totals[1] / counts[1]
    nw = totals[2] / counts[2]
    return {
        "count": int(counts[0]),
        "all_bits": float(a[0]),
        "all_top1": float(a[1]),
        "all_top32": float(a[2]),
        "rep_bits": float(r[0]),
        "rep_top1": float(r[1]),
        "new_bits": float(nw[0]),
        "cond_absent_bits": float(nw[3]),
    }


def main():
    t0 = time.time()
    with np.load(WHITMAN_WEIGHTS) as bank:
        model = Model(bank)
        merges = bank["merges"]
        d27_codes = bank["id_codes"].astype(np.float64)
        content_mask = bank["proj_idf"].astype(np.float64) >= 0.70
        content_mask[0] = False

    train_all, test_poems = split(CORPUS)
    dev_poems = train_all[: len(test_poems)]
    dev_rows = encode(dev_poems, model.terms, merges)
    test_rows = encode(test_poems, model.terms, merges)

    # 1. Calibrate codebook decode gain gamma on dev poems (first 3000 targets).
    print("--- Dev calibration of codebook-similarity gain (38 dev poems, 3000 targets) ---")
    best_g = 0.0
    best_dev = float("inf")
    dev_base = eval_split(model, dev_rows, d27_codes, content_mask, (0.0, 0.0, 0.0), max_targets=3000)
    print(f"  dev baseline: bits={dev_base['all_bits']:.4f} rep={dev_base['rep_bits']:.4f} top1={dev_base['all_top1']:.2%}")
    for g in (0.15, 0.30, 0.50, 0.80):
        res_d = eval_split(model, dev_rows, d27_codes, content_mask, (g, 0.5 * g, 0.0), max_targets=3000)
        print(f"  g={g:.2f} -> bits={res_d['all_bits']:.4f} rep={res_d['rep_bits']:.4f} top1={res_d['all_top1']:.2%}")
        if res_d["all_bits"] < best_dev:
            best_dev = res_d["all_bits"]
            best_g = g
    print(f"Selected gain g={best_g:.2f} (dev_bits={best_dev:.4f})")

    # 2. Evaluate all arms on the 38 held-out test poems (17,157 targets).
    print("\n--- Held-out 38 poems (17,157 targets) ---")
    rng = np.random.default_rng(777)
    shuf_codes = d27_codes.copy()
    perm = rng.permutation(len(d27_codes) - 1) + 1
    shuf_codes[1:] = d27_codes[perm]

    arms = [
        ("P_prod", (0.0, 0.0, 0.0), d27_codes),
        ("B_hop1_codebook", (best_g, 0.0, 0.0), d27_codes),
        ("C_hop2_chain", (best_g, 0.5 * best_g, 0.0), d27_codes),
        ("D_hop3_chain", (best_g, 0.5 * best_g, 0.25 * best_g), d27_codes),
        ("E_hop2_only", (0.0, 0.5 * best_g, 0.0), d27_codes),
        ("F_shuffled_codes", (best_g, 0.5 * best_g, 0.0), shuf_codes),
    ]

    results = {"dev_best_g": best_g, "arms": {}}
    for name, w_tup, cmat in arms:
        r = eval_split(model, test_rows, cmat, content_mask, w_tup)
        results["arms"][name] = r
        print(
            f"  {name:17}: All={r['all_bits']:.4f} (Top1={r['all_top1']:.2%}, Top32={r['all_top32']:.2%}) | "
            f"Rep={r['rep_bits']:.4f} ({r['rep_top1']:.2%}) | CondAbs={r['cond_absent_bits']:.4f}"
        )

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
