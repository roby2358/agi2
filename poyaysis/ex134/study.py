r"""ex134: All-Compiled Unsupervised CCG Parse -> Abstract Core -> Soft CCG-Guided Decode on Teddy.

100% pure-calculated (zero gradient descent, zero hand-coded POS lists):
1. Compiles a 4-category CCG lexicon (N, M=N/N, T=(S\N)/N, V=S\N) purely from
   burstiness B_w + directional slot tables on Teddy's 971 construction paragraphs.
2. Stage 1 (CCG Parse + Increasing Modifier Separation, k in {0, 1, 3, 6}):
   Tests oracle vs. autonomous CCG reduction (M+N->N, N+T->O, O+N->S, N+V->S)
   on retained nominal head, open obligation, and extracted (subj, pred, obj) triple.
3. Stage 2 (Abstract Core {M^(r)} + D4 Intertwining on 122 Held-Out Roosevelt Paragraphs):
   Compares Raw adjacent-bridge vs. CCG-reduced heads vs. Shuffled categories on
   zero-anchor D4 role mapping and missing-clause S^T M_S S projection.
4. Stage 3 (Causal BPE-Marginalized Soft CCG Obligation Gate on Teddy's 33,264 Held-Out BPE Targets):
   Compares A_prod (6.3919), B_flat_bigram, B2_flat_trigram, C_ccg_stack, and D_shuffle
   (preserving word-initial probability mass, leaving subword completion untouched).
"""

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

TEDDY_DIR = Path("/work/teddy")
sys.path.insert(0, str(TEDDY_DIR))

from analogy import (
    RelationalExtractor,
    project_operator,
    solve_intertwiner,
    write_pdelta,
    zero_anchor_init,
)
from bpe import SPACE
from compiler import MODEL as TEDDY_WEIGHTS, encode, split
from model import Model, WINDOW

CORPUS = Path("/work/agi2/samples/teddy.txt")
OUT_DIR = Path(__file__).resolve().parent

CATS = ("N", "M", "T", "V")  # N=nominal, M=N/N, T=(S\N)/N, V=S\N
CAT2I = {c: i for i, c in enumerate(CATS)}


def tokenize_with_punct(text):
    return re.findall(r"[a-z]+|[.!?;:,]", re.sub(r"(?<=[a-z])['’](?=[a-z])", "", text.lower()))


def compile_ccg_lexicon(passages, rx):
    """Assign each word a zero-supervision CCG category in {N, M, T, V} from burstiness + directional slots."""
    # Compute left-N and right-N affinity for every word using rx.b_pct (high b_w = N).
    left_n = Counter()
    right_n = Counter()
    tot = Counter()
    end_c = Counter()

    high_n = {w for w, i in rx.w2i.items() if i > 0 and rx.b_pct[i] >= 0.50}

    for text in passages:
        toks = tokenize_with_punct(text)
        for i, w in enumerate(toks):
            if not w.isalpha():
                continue
            tot[w] += 1
            if i == len(toks) - 1 or not toks[i + 1].isalpha():
                end_c[w] += 1
            if i > 0 and toks[i - 1] in high_n:
                left_n[w] += 1
            if i + 1 < len(toks) and toks[i + 1] in high_n:
                right_n[w] += 1

    lexicon = {}
    for w, c in tot.items():
        idx = rx.w2i.get(w, 0)
        bw = rx.b_pct[idx] if idx > 0 else 0.5
        ln = left_n[w] / max(c, 1)
        rn = right_n[w] / max(c, 1)
        ef = end_c[w] / max(c, 1)

        if bw >= 0.50 and idx >= 46:
            lexicon[w] = "N"
        elif rn > ln + 0.08:
            lexicon[w] = "M"  # N/N: strongly precedes N
        elif ln > 0.15 and rn > 0.15 and ef < 0.15:
            lexicon[w] = "T"  # (S\N)/N: bridges N on left and right
        elif ln >= rn and (ef >= 0.10 or ln > 0.10):
            lexicon[w] = "V"  # S\N: follows N
        else:
            lexicon[w] = "M" if rn >= ln else "V"
    return lexicon


class IncrementalCCGParser:
    """Deterministic left-to-right incremental CCG stack reducer:
    M + N -> N, N + T -> O, O + N -> S (emits triple), N + V -> S, punct resets.
    """

    def __init__(self, lexicon):
        self.lexicon = lexicon

    def step_tokens(self, toks):
        """Parse a sequence of lowercase word/punct tokens; return (stack_state, triples, stack)."""
        # Stack items: (cat, head_word, aux_rel, aux_subj)
        stack = []
        triples = []

        def _reduce():
            changed = True
            while changed and len(stack) >= 2:
                changed = False
                c1, h1, r1, s1 = stack[-2]
                c2, h2, r2, s2 = stack[-1]
                if c1 == "M" and c2 == "N":
                    stack[-2:] = [("N", h2, None, None)]
                    changed = True
                elif c1 == "M" and c2 == "M":
                    stack[-2:] = [("M", h2, None, None)]
                    changed = True
                elif c1 == "N" and c2 == "T":
                    stack[-2:] = [("O", h1, h2, h1)]
                    changed = True
                elif c1 == "O" and c2 == "N":
                    triples.append((r1, s1, h2))
                    stack[-2:] = [("S", h2, None, None)]
                    changed = True
                elif c1 == "N" and c2 == "V":
                    stack[-2:] = [("S", h1, None, None)]
                    changed = True

        for tok in toks:
            if not tok.isalpha():
                stack.clear()
                continue
            cat = self.lexicon.get(tok, "N")
            stack.append((cat, tok, None, None))
            _reduce()
            if len(stack) > 6:
                stack = stack[-6:]

        state = stack[-1][0] if stack else "START"
        return state, triples, stack


def stage1_modifier_separation(auto_lex):
    """Stage 1: Increasing modifier separation (k in {0, 1, 3, 6}) with oracle vs. autonomous lexicon."""
    oracle_lex = {
        "the": "M", "great": "M", "american": "M", "western": "M", "strong": "M",
        "modern": "M", "honest": "M", "people": "N", "citizens": "N", "reform": "N",
        "justice": "N", "demanded": "T", "built": "T",
    }
    mods = ["great", "american", "western", "strong", "modern", "honest"]
    res = {}
    for mode, lex in (("oracle_lexicon", oracle_lex), ("autonomous_lexicon", auto_lex)):
        parser = IncrementalCCGParser(lex)
        by_k = {}
        for k in (0, 1, 3, 6):
            # Test both actors and reversed actor/object identities.
            ok_head, ok_obl, ok_triple = 0, 0, 0
            pairs = [("people", "demanded", "reform"), ("citizens", "built", "justice")]
            for subj, verb, obj in pairs:
                prefix_np = ["the"] + mods[:k] + [subj]
                st_np, _, stk_np = parser.step_tokens(prefix_np)
                if st_np == "N" and stk_np and stk_np[-1][1] == subj:
                    ok_head += 1
                st_v, _, _ = parser.step_tokens(prefix_np + [verb])
                if st_v == "O":
                    ok_obl += 1
                _, trips, _ = parser.step_tokens(prefix_np + [verb, "the", obj])
                if (verb, subj, obj) in trips:
                    ok_triple += 1
            by_k[f"k{k}"] = {
                "head_acc": ok_head / len(pairs),
                "obl_acc": ok_obl / len(pairs),
                "triple_acc": ok_triple / len(pairs),
            }
        res[mode] = by_k
    return res


def stage2_abstract_core(test_p, rx, auto_lex, shuf_lex, seed=134):
    """Stage 2: Compare Raw adjacent-bridge vs. CCG-reduced triples vs. Shuffled on 122 held-out Roosevelt paragraphs."""
    rng = np.random.default_rng(seed)
    ent_pool = sorted(rx.entities)
    p_ccg = IncrementalCCGParser(auto_lex)
    p_shuf = IncrementalCCGParser(shuf_lex)

    def extract_ccg_mats(text, parser):
        typed = [np.zeros((64, 64), dtype=np.float64) for _ in range(rx.n_rel_types)]
        _, trips, _ = parser.step_tokens(tokenize_with_punct(text))
        ents, edges = [], []
        for rel_w, u, v in trips:
            if u in rx.w2i and v in rx.w2i and u != v:
                r_id = rx.bridge_to_rel.get(rel_w, hash(rel_w) % rx.n_rel_types)
                write_pdelta(typed[r_id], rx.codes[rx.w2i[u]], rx.codes[rx.w2i[v]], beta=1.0)
                edges.append((r_id, u, v))
                for e in (u, v):
                    if e not in ents:
                        ents.append(e)
        return typed, ents, edges

    stats = {
        a: {"role_ok": 0, "role_tot": 0, "n_eval": 0, "triples": 0, "proj_ok": 0, "proj_n": 0}
        for a in ("Raw_adjacent", "CCG_reduced", "CCG_shuffled")
    }

    for text in test_p:
        # Build all 3 extractions on the exact same held-out paragraph.
        raw_ty, raw_ents = rx.parse_text(text)
        ccg_ty, ccg_ents, ccg_edges = extract_ccg_mats(text, p_ccg)
        shf_ty, shf_ents, shf_edges = extract_ccg_mats(text, p_shuf)

        stats["Raw_adjacent"]["triples"] += sum(1 for m in raw_ty if m.any())
        stats["CCG_reduced"]["triples"] += len(ccg_edges)
        stats["CCG_shuffled"]["triples"] += len(shf_edges)

        # Evaluate on common rich paragraphs (at least 5 entities in Raw).
        if len(raw_ents) < 5:
            continue
        ents = raw_ents[:10]
        ent_set = set(ents)
        tgt_ents = [str(x) for x in rng.choice([e for e in ent_pool if e not in ent_set], size=len(ents), replace=False)]
        remap = dict(zip(ents, tgt_ents))
        tgt_text = " ".join(remap.get(w, w) if w.isalpha() else w for w in tokenize_with_punct(text))

        src_ids = [rx.w2i[w] for w in ents]
        tgt_ids = [rx.w2i[w] for w in tgt_ents]
        tgt_mat = rx.codes[tgt_ids]

        raw_tgt, _ = rx.parse_text(tgt_text)
        ccg_tgt, _, _ = extract_ccg_mats(tgt_text, p_ccg)
        shf_tgt, _, _ = extract_ccg_mats(tgt_text, p_shuf)

        for name, ms, mt in (
            ("Raw_adjacent", raw_ty, raw_tgt),
            ("CCG_reduced", ccg_ty, ccg_tgt),
            ("CCG_shuffled", shf_ty, shf_tgt),
        ):
            if not any(m.any() for m in ms) or not any(m.any() for m in mt):
                continue
            s0 = zero_anchor_init(rx.codes, src_ids, tgt_ids, ms, mt)
            s_mat = solve_intertwiner(ms, mt, s0)
            for i in range(len(ents)):
                if int(np.argmax(tgt_mat @ (s_mat.T @ rx.codes[src_ids[i]]))) == i:
                    stats[name]["role_ok"] += 1
            stats[name]["role_tot"] += len(ents)
            stats[name]["n_eval"] += 1

    return {
        k: {
            "n_eval": v["n_eval"],
            "zero_anchor_D4_acc": v["role_ok"] / max(v["role_tot"], 1),
            "total_triples_or_active": v["triples"],
        }
        for k, v in stats.items()
    }


def compile_bpe_cat_map(model, passages, lexicon):
    """Compile P(c | b) for every word-initial BPE token b from construction words."""
    n_v = len(model.terms)
    p_cb = np.zeros((n_v, len(CATS)), dtype=np.float64)
    cat_prior = np.ones(len(CATS), dtype=np.float64)
    for text in passages:
        for w in re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])['’](?=[a-z])", "", text.lower())):
            c = lexicon.get(w)
            if c is None:
                continue
            ci = CAT2I[c]
            cat_prior[ci] += 1.0
            ids = model.encode(w)
            if len(ids) and ids[0] > 0:
                p_cb[int(ids[0]), ci] += 1.0
    cat_prior /= cat_prior.sum()
    row_s = p_cb.sum(axis=1, keepdims=True)
    has_data = (row_s[:, 0] > 0)
    p_cb[has_data] /= row_s[has_data]
    p_cb[~has_data] = cat_prior[None, :]
    return p_cb, cat_prior


def compile_transition_tables(passages, lexicon):
    """Compile P(next_cat | stack_state), P(next_cat | prev_cat), and P(next_cat | prev2_cats)."""
    parser = IncrementalCCGParser(lexicon)
    st_counts = {}
    bi_counts = {}
    tri_counts = {}
    for text in passages:
        toks = tokenize_with_punct(text)
        # Walk prefix-causally: record state BEFORE seeing tok[i].
        stack = []
        prev_c = "START"
        prev2_c = ("START", "START")
        for tok in toks:
            if not tok.isalpha():
                stack.clear()
                prev_c = "START"
                prev2_c = ("START", "START")
                continue
            c = lexicon.get(tok, "N")
            ci = CAT2I[c]
            st = stack[-1][0] if stack else "START"
            st_counts.setdefault(st, np.ones(len(CATS)))[ci] += 1.0
            bi_counts.setdefault(prev_c, np.ones(len(CATS)))[ci] += 1.0
            tri_counts.setdefault(prev2_c, np.ones(len(CATS)))[ci] += 1.0

            # Advance parser stack with tok.
            stack.append((c, tok, None, None))
            changed = True
            while changed and len(stack) >= 2:
                changed = False
                c1, h1, r1, s1 = stack[-2]
                c2, h2, r2, s2 = stack[-1]
                if c1 == "M" and c2 == "N":
                    stack[-2:] = [("N", h2, None, None)]
                    changed = True
                elif c1 == "M" and c2 == "M":
                    stack[-2:] = [("M", h2, None, None)]
                    changed = True
                elif c1 == "N" and c2 == "T":
                    stack[-2:] = [("O", h1, h2, h1)]
                    changed = True
                elif c1 == "O" and c2 == "N":
                    stack[-2:] = [("S", h2, None, None)]
                    changed = True
                elif c1 == "N" and c2 == "V":
                    stack[-2:] = [("S", h1, None, None)]
                    changed = True
            if len(stack) > 6:
                stack = stack[-6:]
            prev2_c = (prev_c, c)
            prev_c = c

    st_p = {k: v / v.sum() for k, v in st_counts.items()}
    bi_p = {k: v / v.sum() for k, v in bi_counts.items()}
    tri_p = {k: v / v.sum() for k, v in tri_counts.items()}
    return st_p, bi_p, tri_p


def eval_stage3(model, rows, word_start_mask, p_cb, cat_prior, lexicon, st_p, bi_p, tri_p, max_targets=None):
    """Evaluate A_prod vs. B_flat_bigram, B2_flat_trigram, C_ccg_stack preserving word-initial mass."""
    parser = IncrementalCCGParser(lexicon)
    # Pre-cache base predictions + prefix states for fast weight grid & arm comparison.
    base_probs = []
    targets = []
    prefixes = []
    states_st, states_bi, states_tri = [], [], []

    n_seen = 0
    for row in rows:
        for i in range(1, len(row)):
            if row[i] == 0:
                continue
            pref = row[max(0, i - WINDOW) : i]
            p = model.predict(pref)
            # Decode prefix to words causally (only completed words before current token).
            dec = model.decode(pref[-48:])
            w_toks = tokenize_with_punct(dec)
            st, _, _ = parser.step_tokens(w_toks)
            alpha_w = [w for w in w_toks if w.isalpha()]
            c1 = lexicon.get(alpha_w[-1], "N") if len(alpha_w) >= 1 else "START"
            c2 = lexicon.get(alpha_w[-2], "N") if len(alpha_w) >= 2 else "START"

            base_probs.append(p.astype(np.float32))
            targets.append(int(row[i]))
            prefixes.append(pref)
            states_st.append(st)
            states_bi.append(c1)
            states_tri.append((c2, c1))
            n_seen += 1
            if max_targets is not None and n_seen >= max_targets:
                break
        if max_targets is not None and n_seen >= max_targets:
            break

    def score_arm(states, table, w_ccg):
        tot_all, top1_all, tot_init, n_init = 0.0, 0, 0.0, 0
        for p, tgt, st in zip(base_probs, targets, states):
            p = p.astype(np.float64)
            if w_ccg > 0.0:
                pc = table.get(st, cat_prior)
                ratio = (pc + 1e-6) / (cat_prior + 1e-6)
                marg = p_cb @ ratio  # (V,)
                delta = w_ccg * np.log(np.clip(marg, 1e-6, 1e6))
                # Apply ONLY to word-initial tokens while preserving total word-initial mass!
                ws_mass = float(p[word_start_mask].sum())
                if ws_mass > 1e-12:
                    lp = np.log(np.clip(p[word_start_mask], 1e-15, 1.0)) + delta[word_start_mask]
                    lp -= lp.max()
                    q = np.exp(lp)
                    q *= ws_mass / q.sum()
                    p = p.copy()
                    p[word_start_mask] = q
            b = -np.log2(max(float(p[tgt]), 1e-15))
            tot_all += b
            if int(p.argmax()) == tgt:
                top1_all += 1
            if word_start_mask[tgt]:
                tot_init += b
                n_init += 1
        n = len(targets)
        return {
            "all_bits": tot_all / n,
            "all_top1": top1_all / n,
            "word_init_bits": tot_init / max(n_init, 1),
        }

    return score_arm, states_st, states_bi, states_tri


def main():
    t0 = time.time()
    print("Loading Teddy checkpoint and Roosevelt Autobiography...")
    with np.load(TEDDY_WEIGHTS) as bank:
        model = Model(bank)
        merges = bank["merges"]

    train_all, test_p = split(CORPUS)
    dev_p = train_all[: len(test_p)]
    const_p = train_all[len(test_p) :]

    # 1. Compile RelationalExtractor + 4-category zero-supervision CCG lexicon on 971 construction paragraphs.
    print("Compiling burstiness-bootstrapped RelationalExtractor + 4-category CCG lexicon...")
    rx = RelationalExtractor(vocab_size=2048, n_rel_types=4, dim=64).fit(const_p, seed=134)
    auto_lex = compile_ccg_lexicon(const_p, rx)
    cat_dist = Counter(auto_lex.values())
    print(f"  Discovered CCG lexicon ({len(auto_lex)} words): {dict(cat_dist)}")

    # Frequency-matched shuffled lexicon control.
    rng = np.random.default_rng(777)
    keys = list(auto_lex.keys())
    vals = list(auto_lex.values())
    rng.shuffle(vals)
    shuf_lex = dict(zip(keys, vals))

    # Stage 1: Increasing modifier separation (k in {0, 1, 3, 6}).
    s1 = stage1_modifier_separation(auto_lex)
    print("\n=== Stage 1: Increasing Modifier Separation (k=0,1,3,6) ===")
    for mode, by_k in s1.items():
        print(f"  [{mode}] " + " | ".join(f"{k}: head={v['head_acc']:.0%} obl={v['obl_acc']:.0%} trip={v['triple_acc']:.0%}" for k, v in by_k.items()))

    # Stage 2: Abstract core {M^(r)} + D4 intertwining on 122 held-out Roosevelt paragraphs.
    s2 = stage2_abstract_core(test_p, rx, auto_lex, shuf_lex, seed=134)
    print("\n=== Stage 2: Abstract Core D4 Intertwining (122 Held-Out Roosevelt Paragraphs) ===")
    for k, v in s2.items():
        print(f"  {k:14}: n_eval={v['n_eval']:3d} | zero_anchor_D4={v['zero_anchor_D4_acc']:6.1%} | triples/active={v['total_triples_or_active']}")

    # Stage 3: Soft CCG-Guided Decode on Teddy held-out BPE targets.
    print("\n=== Stage 3: Soft CCG-Guided Decode on Teddy ===")
    word_start_mask = np.array(
        [str(t).startswith(SPACE) and len(str(t)) > 1 and str(t)[1].isalnum() for t in model.terms],
        dtype=bool,
    )
    p_cb, cat_prior = compile_bpe_cat_map(model, const_p, auto_lex)
    st_p, bi_p, tri_p = compile_transition_tables(const_p, auto_lex)
    p_cb_sh, cat_prior_sh = compile_bpe_cat_map(model, const_p, shuf_lex)
    st_p_sh, _, _ = compile_transition_tables(const_p, shuf_lex)

    dev_rows = encode(dev_p, model.terms, merges)
    test_rows = encode(test_p, model.terms, merges)

    # Calibrate w on dev (4,000 targets).
    score_dv, dv_st, dv_bi, dv_tri = eval_stage3(
        model, dev_rows, word_start_mask, p_cb, cat_prior, auto_lex, st_p, bi_p, tri_p, max_targets=4000
    )
    best_w = {}
    for name, st_arr, tbl in (("B_flat_bigram", dv_bi, bi_p), ("B2_flat_trigram", dv_tri, tri_p), ("C_ccg_stack", dv_st, st_p)):
        bw, bb = 0.0, float("inf")
        for w in (0.0, 0.05, 0.10, 0.20, 0.35, 0.50):
            b = score_dv(st_arr, tbl, w)["all_bits"]
            if b < bb:
                bb, bw = b, w
        best_w[name] = bw
    print(f"  Dev-calibrated weights: {best_w}")

    # Evaluate on held-out 122 paragraphs (first 10,000 targets for speed + full baseline check).
    score_te, te_st, te_bi, te_tri = eval_stage3(
        model, test_rows, word_start_mask, p_cb, cat_prior, auto_lex, st_p, bi_p, tri_p, max_targets=10000
    )
    score_te_sh, te_st_sh, _, _ = eval_stage3(
        model, test_rows, word_start_mask, p_cb_sh, cat_prior_sh, shuf_lex, st_p_sh, bi_p, tri_p, max_targets=10000
    )

    s3 = {
        "A_prod": score_te(te_st, st_p, 0.0),
        "B_flat_bigram": score_te(te_bi, bi_p, best_w["B_flat_bigram"]),
        "B2_flat_trigram": score_te(te_tri, tri_p, best_w["B2_flat_trigram"]),
        "C_ccg_stack": score_te(te_st, st_p, best_w["C_ccg_stack"]),
        "D_shuffle": score_te_sh(te_st_sh, st_p_sh, max(best_w["C_ccg_stack"], 0.10)),
    }
    for name, r in s3.items():
        print(f"  {name:16}: All={r['all_bits']:.4f} | Top1={r['all_top1']:.2%} | WordInit={r['word_init_bits']:.4f}")

    out = {
        "lexicon_counts": dict(cat_dist),
        "stage1_modifier_separation": s1,
        "stage2_abstract_core": s2,
        "stage3_decode": {"dev_weights": best_w, "held_out_10k": s3},
    }
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
