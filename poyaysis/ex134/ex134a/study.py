r"""ex134a: Beam CCG (Multiple Competing Decompositions Side-by-Side) on Teddy.

Replaces ex134's brittle hard 1-category-per-word assignment with a soft
probabilistic lexicon P(c | w) over {N, M, T, V} and a K=6 parallel beam of
competing CCG decompositions scored by lexical log-prob + slash-reduction
coherence, choosing the strongest decomposition per clause.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study import (
    CATS,
    CORPUS,
    IncrementalCCGParser,
    RelationalExtractor,
    compile_ccg_lexicon,
    solve_intertwiner,
    split,
    tokenize_with_punct,
    write_pdelta,
    zero_anchor_init,
)

OUT_DIR = Path(__file__).resolve().parent


def compile_soft_ccg_lexicon(passages, rx):
    """Compile soft category distributions P(c | w) over {N, M, T, V} purely from burstiness + slots."""
    left_n, right_n, tot, end_c = Counter(), Counter(), Counter(), Counter()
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

    soft_lex = {}
    for w, c in tot.items():
        idx = rx.w2i.get(w, 0)
        bw = rx.b_pct[idx] if idx > 0 else 0.5
        ln = left_n[w] / max(c, 1)
        rn = right_n[w] / max(c, 1)
        ef = end_c[w] / max(c, 1)

        # Unnormalized log-affinities for (N, M, T, V) — soft, never hard-zeroing T vs V!
        s_n = 3.0 * (bw - 0.45) if idx >= 46 else -2.0
        s_m = 2.5 * (rn - ln) + 1.5 * (0.5 - bw)
        s_t = 2.5 * min(ln, rn) + 1.5 * (0.5 - bw) + 0.5 * (1.0 - ef)
        s_v = 2.0 * ln + 1.0 * ef + 1.0 * (0.5 - bw) - 1.5 * rn
        scores = np.array([s_n, s_m, s_t, s_v], dtype=np.float64)
        scores -= scores.max()
        p = np.exp(scores)
        p /= p.sum()
        soft_lex[w] = p
    return soft_lex


class BeamCCGParser:
    """Keep K=6 competing CCG decompositions side-by-side and choose the strongest."""

    def __init__(self, soft_lex, beam_size=6, reduce_bonus=1.2):
        self.soft_lex = soft_lex
        self.beam_size = beam_size
        self.reduce_bonus = reduce_bonus
        self.default_p = np.array([0.40, 0.20, 0.20, 0.20], dtype=np.float64)

    @staticmethod
    def _reduce_stack(stack, triples, bonus):
        st = list(stack)
        tr = list(triples)
        gained = 0.0
        changed = True
        while changed and len(st) >= 2:
            changed = False
            c1, h1, r1, s1 = st[-2]
            c2, h2, r2, s2 = st[-1]
            if c1 == "M" and c2 == "N":
                st[-2:] = [("N", h2, None, None)]
                gained += bonus
                changed = True
            elif c1 == "M" and c2 == "M":
                st[-2:] = [("M", h2, None, None)]
                gained += 0.5 * bonus
                changed = True
            elif c1 == "N" and c2 == "T":
                st[-2:] = [("O", h1, h2, h1)]
                gained += 0.8 * bonus
                changed = True
            elif c1 == "O" and c2 == "N":
                tr.append((r1, s1, h2))
                st[-2:] = [("S", h2, None, None)]
                gained += 1.5 * bonus
                changed = True
            elif c1 == "N" and c2 == "V":
                st[-2:] = [("S", h1, None, None)]
                gained += 0.6 * bonus
                changed = True
        if len(st) > 6:
            st = st[-6:]
        return tuple(st), tuple(tr), gained

    def parse_clause(self, toks):
        """Parse one clause with K competing decompositions; return best (state, triples, stack)."""
        # Beam entry: (score, stack_tuple, triples_tuple)
        beam = [(0.0, (), ())]
        for tok in toks:
            if not tok.isalpha():
                continue
            probs = self.soft_lex.get(tok, self.default_p)
            # Consider top-2 categories for this word.
            top_cats = np.argsort(-probs)[:2]
            next_beam = []
            for sc, st, tr in beam:
                for ci in top_cats:
                    p_c = float(probs[ci])
                    if p_c < 0.05:
                        continue
                    cat = CATS[ci]
                    new_st, new_tr, gain = self._reduce_stack(
                        st + ((cat, tok, None, None),), tr, self.reduce_bonus
                    )
                    next_beam.append((sc + np.log(p_c + 1e-9) + gain, new_st, new_tr))
            # Prune to top-K unique stack signatures.
            next_beam.sort(key=lambda x: x[0], reverse=True)
            seen = set()
            pruned = []
            for item in next_beam:
                sig = (tuple(x[0] for x in item[1]), len(item[2]))
                if sig not in seen:
                    seen.add(sig)
                    pruned.append(item)
                    if len(pruned) >= self.beam_size:
                        break
            beam = pruned if pruned else beam

        # Prefer complete S clauses (penalize dangling unreduced items at clause end).
        best = max(beam, key=lambda x: x[0] - 0.5 * max(0, len(x[1]) - 1))
        st_final = best[1][-1][0] if best[1] else "START"
        return st_final, list(best[2]), list(best[1])

    def parse_text_triples(self, text):
        all_triples = []
        clause = []
        for tok in tokenize_with_punct(text):
            if tok.isalpha():
                clause.append(tok)
            else:
                if clause:
                    _, tr, _ = self.parse_clause(clause)
                    all_triples.extend(tr)
                    clause = []
        if clause:
            _, tr, _ = self.parse_clause(clause)
            all_triples.extend(tr)
        return all_triples


def main():
    t0 = time.time()
    train_all, test_p = split(CORPUS)
    const_p = train_all[len(test_p) :]

    rx = RelationalExtractor(vocab_size=2048, n_rel_types=4, dim=64).fit(const_p, seed=134)
    hard_lex = compile_ccg_lexicon(const_p, rx)
    soft_lex = compile_soft_ccg_lexicon(const_p, rx)

    hard_parser = IncrementalCCGParser(hard_lex)
    beam_parser = BeamCCGParser(soft_lex, beam_size=6, reduce_bonus=1.2)

    # Stage 1: Increasing modifier separation (k in {0, 1, 3, 6}) — Hard vs. Beam CCG!
    mods = ["great", "american", "western", "strong", "modern", "honest"]
    pairs = [("people", "demanded", "reform"), ("citizens", "built", "justice")]
    s1 = {}
    for name, parser_type in (("Hard_CCG_ex134", "hard"), ("Beam_CCG_K6", "beam")):
        by_k = {}
        for k in (0, 1, 3, 6):
            ok_h, ok_o, ok_t = 0, 0, 0
            for subj, verb, obj in pairs:
                pref_np = ["the"] + mods[:k] + [subj]
                if parser_type == "hard":
                    st_np, _, stk_np = hard_parser.step_tokens(pref_np)
                    st_v, _, _ = hard_parser.step_tokens(pref_np + [verb])
                    _, trips, _ = hard_parser.step_tokens(pref_np + [verb, "the", obj])
                else:
                    st_np, _, stk_np = beam_parser.parse_clause(pref_np)
                    st_v, _, _ = beam_parser.parse_clause(pref_np + [verb])
                    _, trips, _ = beam_parser.parse_clause(pref_np + [verb, "the", obj])
                if st_np == "N" and stk_np and stk_np[-1][1] == subj:
                    ok_h += 1
                if st_v == "O":
                    ok_o += 1
                if (verb, subj, obj) in trips:
                    ok_t += 1
            by_k[f"k{k}"] = {"head": ok_h / len(pairs), "obl": ok_o / len(pairs), "triple": ok_t / len(pairs)}
        s1[name] = by_k
        print(f"Stage 1 [{name:14}]: " + " | ".join(f"{k}: h={v['head']:.0%} o={v['obl']:.0%} t={v['triple']:.0%}" for k, v in by_k.items()))

    # Stage 2: Abstract Core D4 Intertwining on 122 held-out Roosevelt paragraphs.
    rng = np.random.default_rng(134)
    ent_pool = sorted(rx.entities)

    def mats_from_triples(trips):
        typed = [np.zeros((64, 64), dtype=np.float64) for _ in range(rx.n_rel_types)]
        n_ok = 0
        for rel_w, u, v in trips:
            if u in rx.w2i and v in rx.w2i and u != v:
                r_id = rx.bridge_to_rel.get(rel_w, hash(rel_w) % rx.n_rel_types)
                write_pdelta(typed[r_id], rx.codes[rx.w2i[u]], rx.codes[rx.w2i[v]], beta=1.0)
                n_ok += 1
        return typed, n_ok

    stats = {a: {"ok": 0, "tot": 0, "n_eval": 0, "triples": 0} for a in ("Raw_adjacent", "Hard_CCG", "Beam_CCG_K6")}
    for text in test_p:
        raw_ty, raw_ents = rx.parse_text(text)
        _, h_trips, _ = hard_parser.step_tokens(tokenize_with_punct(text))
        b_trips = beam_parser.parse_text_triples(text)
        hard_ty, h_n = mats_from_triples(h_trips)
        beam_ty, b_n = mats_from_triples(b_trips)
        stats["Hard_CCG"]["triples"] += h_n
        stats["Beam_CCG_K6"]["triples"] += b_n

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
        _, h_tgt_tr, _ = hard_parser.step_tokens(tokenize_with_punct(tgt_text))
        hard_tgt, _ = mats_from_triples(h_tgt_tr)
        beam_tgt, _ = mats_from_triples(beam_parser.parse_text_triples(tgt_text))

        for name, ms, mt in (("Raw_adjacent", raw_ty, raw_tgt), ("Hard_CCG", hard_ty, hard_tgt), ("Beam_CCG_K6", beam_ty, beam_tgt)):
            if not any(m.any() for m in ms) or not any(m.any() for m in mt):
                continue
            s0 = zero_anchor_init(rx.codes, src_ids, tgt_ids, ms, mt)
            s_mat = solve_intertwiner(ms, mt, s0)
            for i in range(len(ents)):
                if int(np.argmax(tgt_mat @ (s_mat.T @ rx.codes[src_ids[i]]))) == i:
                    stats[name]["ok"] += 1
            stats[name]["tot"] += len(ents)
            stats[name]["n_eval"] += 1

    s2 = {k: {"n_eval": v["n_eval"], "zero_anchor_D4": v["ok"] / max(v["tot"], 1), "triples": v["triples"]} for k, v in stats.items()}
    print("\n=== Stage 2: Abstract Core D4 (122 Held-Out Roosevelt Paragraphs) ===")
    for k, v in s2.items():
        print(f"  {k:14}: n_eval={v['n_eval']:3d} | zero_anchor_D4={v['zero_anchor_D4']:6.1%} | triples={v['triples']}")

    out = {"stage1": s1, "stage2": s2}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
