r"""ex134b: Beam CCG (K=6) on LittleStories (samples/data00.json).

Repeats ex134a's all-compiled 4-category Beam CCG vs. Hard CCG vs. Raw_adjacent
on 1,000 construction + 120 held-out LittleStories (clean SVO prose).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study import (
    IncrementalCCGParser,
    RelationalExtractor,
    compile_ccg_lexicon,
    solve_intertwiner,
    tokenize_with_punct,
    write_pdelta,
    zero_anchor_init,
)

import importlib.util

_spec = importlib.util.spec_from_file_location("ex134a_study", str(Path(__file__).resolve().parent.parent / "ex134a" / "study.py"))
_ex134a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex134a)
BeamCCGParser = _ex134a.BeamCCGParser
compile_soft_ccg_lexicon = _ex134a.compile_soft_ccg_lexicon

DATA_PATH = Path("/work/agi2/samples/data00.json")
OUT_DIR = Path(__file__).resolve().parent


def main():
    t0 = time.time()
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    const_s = [item["story"] for item in raw[:1000]]
    test_s = [item["story"] for item in raw[1000:1120]]

    rx = RelationalExtractor(vocab_size=2048, n_rel_types=4, dim=64).fit(const_s, seed=1342)
    hard_lex = compile_ccg_lexicon(const_s, rx)
    soft_lex = compile_soft_ccg_lexicon(const_s, rx)

    hard_parser = IncrementalCCGParser(hard_lex)
    beam_parser = BeamCCGParser(soft_lex, beam_size=6, reduce_bonus=1.2)

    # Stage 1: Modifier separation with LittleStories words!
    mods = ["big", "little", "shiny", "red", "happy", "old"]
    pairs = [("lily", "found", "ball"), ("tom", "saw", "dog")]
    s1 = {}
    for name, ptype in (("Hard_CCG", "hard"), ("Beam_CCG_K6", "beam")):
        by_k = {}
        for k in (0, 1, 3, 6):
            ok_h, ok_o, ok_t = 0, 0, 0
            for subj, verb, obj in pairs:
                pref_np = ["the"] + mods[:k] + [subj]
                if ptype == "hard":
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
        print(f"Stage 1 [{name:12}]: " + " | ".join(f"{k}: h={v['head']:.0%} o={v['obl']:.0%} t={v['triple']:.0%}" for k, v in by_k.items()))

    # Stage 2: Abstract Core D4 Intertwining on 120 held-out LittleStories.
    rng = np.random.default_rng(1342)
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
    for text in test_s:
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
    print("\n=== Stage 2: Abstract Core D4 (120 Held-Out LittleStories) ===")
    for k, v in s2.items():
        print(f"  {k:14}: n_eval={v['n_eval']:3d} | zero_anchor_D4={v['zero_anchor_D4']:6.1%} | triples={v['triples']}")

    out = {"stage1": s1, "stage2": s2}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
