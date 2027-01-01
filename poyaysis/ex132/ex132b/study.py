"""ex132b: E_ctx Hard Structural Filtering for (1) Real LittleStories Coreference
and (2) Real Whitman/Roosevelt Typed {M^(r)} Entity-vs-Bridge Separation.

Zero gradient descent, zero hardcoded POS/verb/pronoun lists.
"""

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study import DATA_PATH, compile_all, e_ctx, logit, poe_coref, sigmoid, tokenize

_spec = importlib.util.spec_from_file_location("ex131_study", "/work/agi2/poyaysis/ex131/study.py")
_ex131 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex131)
TEDDY_PATH = _ex131.TEDDY_PATH
WHITMAN_PATH = _ex131.WHITMAN_PATH
load_teddy_paragraphs = _ex131.load_teddy_paragraphs
load_whitman_poems = _ex131.load_whitman_poems
solve_d4_multi = _ex131.solve_d4_multi
split_clauses = _ex131.split_clauses
tokenize_words = _ex131.tokenize_words
write_pdelta = _ex131.write_pdelta
zero_anchor_s0 = _ex131.zero_anchor_s0

OUT_DIR = Path(__file__).resolve().parent


def part1_littlestories_hard_gate():
    """Test hard E_ctx >= tau candidate gating on real unseen LittleStories."""
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    train_stories = [item["story"] for item in raw[:10000]]
    eval_stories = [item["story"] for item in raw[10000:10200]]

    m = compile_all(train_stories)
    w2i = m["w2i"]
    pronouns = {"she", "he", "it"}

    print("=== Part 1: Real Unseen LittleStories (IDF-only vs. Hard E_ctx >= 0.65 Gate) ===")
    samples = []
    for story in eval_stories[:20]:
        toks = tokenize(story)
        ids = [w2i.get(w, 0) for w in toks]
        for idx, (w, wid) in enumerate(zip(toks, ids)):
            if w in pronouns and idx >= 4:
                cpos_all = [p for p in range(max(0, idx - 16), idx) if ids[p] != 0 and m["idf"][ids[p]] >= 0.90]
                if len(cpos_all) < 2:
                    continue
                e_all = [e_ctx(m, ids, p, prefix_only=True) for p in cpos_all]
                cpos_gate = [p for p, ev in zip(cpos_all, e_all) if ev >= 0.65]
                if not cpos_gate:
                    cpos_gate = [cpos_all[int(np.argmax(e_all))]]

                a_old, _ = poe_coref(m, cpos_all, [ids[p] for p in cpos_all], idx, wid, mode="para")
                a_new, _ = poe_coref(m, cpos_gate, [ids[p] for p in cpos_gate], idx, wid, mode="para")
                s = {
                    "pronoun": w,
                    "idf_only": f"{toks[cpos_all[int(np.argmax(a_old))]]} ({a_old.max():.2f})",
                    "ectx_gated": f"{toks[cpos_gate[int(np.argmax(a_new))]]} ({a_new.max():.2f})",
                    "n_cands": f"{len(cpos_all)}->{len(cpos_gate)}",
                    "context": " ".join(toks[max(0, idx - 12) : idx + 3]),
                }
                samples.append(s)
                print(f"  [{s['pronoun']}] old={s['idf_only']:18} | gated={s['ectx_gated']:18} ({s['n_cands']:6}) ... {s['context']}")
                if len(samples) >= 8:
                    break
        if len(samples) >= 8:
            break
    return samples


def compile_ectx_corpus(passages, vocab_size=2048, n_rel_types=4, dim=64, seed=132):
    """Use burstiness B_w + slot tables F_delta to separate entities (high b_w) from bridges (low b_w)."""
    freq = Counter()
    rows = []
    for text in passages:
        toks = tokenize_words(text)
        freq.update(toks)
        rows.append(toks)

    terms = ["<unk>"] + [w for w, _ in freq.most_common(vocab_size - 1)]
    w2i = {w: i for i, w in enumerate(terms)}
    n = len(terms)
    id_rows = [np.array([w2i.get(w, 0) for w in toks], dtype=int) for toks in rows]

    # Burstiness B_w -> within-frequency-band percentile b_w.
    tok_c = np.bincount(np.concatenate(id_rows), minlength=n)
    obs_pairs = np.zeros(n, dtype=np.float64)
    doc_len_pairs = 0.0
    total_n = 0.0
    for r in id_rows:
        L = len(r)
        if L < 2:
            continue
        doc_len_pairs += L * (L - 1)
        total_n += L
        uniq, cnts = np.unique(r, return_counts=True)
        obs_pairs[uniq] += cnts * (cnts - 1)
    exp_pairs = tok_c * np.maximum(tok_c - 1, 0) * (doc_len_pairs / max(total_n * (total_n - 1), 1.0))
    burst_raw = np.log((obs_pairs + 5.0) / (exp_pairs + 5.0))
    burst_raw[0] = 0.0

    b_pct = np.full(n, 0.5, dtype=np.float64)
    b_pct[0] = 0.01
    log_f = np.log1p(tok_c[1:])
    bands = np.floor(log_f * 2.0).astype(int)
    for b_id in np.unique(bands):
        m_idx = np.where(bands == b_id)[0] + 1
        vals = burst_raw[m_idx]
        if len(vals) > 1:
            order = np.argsort(vals)
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = (np.arange(len(vals)) + 0.5) / len(vals)
            b_pct[m_idx] = np.clip(ranks, 0.02, 0.98)

    # Pure burstiness-guided split (excluding top 45 function words):
    # - Bridges: non-function words with freq >= 10 and LOW burstiness (b_pct < 0.40) -> verbs/prepositions/modifiers!
    # - Entities: non-function words with HIGH burstiness (b_pct >= 0.40) -> persistent story/poem entities!
    func_words = set(terms[1:46])
    bridges = [terms[i] for i in range(46, n) if tok_c[i] >= 10 and b_pct[i] < 0.40]
    bridge_set = set(bridges)
    entities = {terms[i] for i in range(46, n) if terms[i] not in bridge_set}

    # Cluster bridges into R=4 latent relation types via left/right entity co-occurrence.
    top_ents = [w for w in terms[46:] if w in entities][:400]
    e2i = {e: i for i, e in enumerate(top_ents)}
    n_e = len(top_ents)
    b2i = {b: i for i, b in enumerate(bridges)}
    b_prof = np.zeros((len(bridges), 2 * n_e), dtype=np.float64)
    for text in passages:
        for cl in split_clauses(text):
            toks = tokenize_words(cl)
            ents_pos = [(idx, t) for idx, t in enumerate(toks) if t in e2i]
            for idx, t in enumerate(toks):
                if t in b2i:
                    prev_e = [e for p, e in ents_pos if p < idx]
                    next_e = [e for p, e in ents_pos if p > idx]
                    if prev_e:
                        b_prof[b2i[t], e2i[prev_e[-1]]] += 1.0
                    if next_e:
                        b_prof[b2i[t], n_e + e2i[next_e[0]]] += 1.0

    b_unit = b_prof / np.linalg.norm(b_prof, axis=1, keepdims=True).clip(1e-12)
    k = min(n_rel_types, len(bridges))
    chosen = [0]
    min_d = np.full(len(bridges), np.inf)
    for _ in range(1, k):
        d = 1.0 - (b_unit @ b_unit[chosen[-1]])
        min_d = np.minimum(min_d, d)
        chosen.append(int(np.argmax(min_d)))
    centroids = b_unit[chosen].copy()
    for _ in range(12):
        assign = np.argmax(b_unit @ centroids.T, axis=1)
        for c_idx in range(k):
            members = b_unit[assign == c_idx]
            if len(members):
                mv = members.mean(axis=0)
                centroids[c_idx] = mv / max(float(np.linalg.norm(mv)), 1e-12)
    assign = np.argmax(b_unit @ centroids.T, axis=1)
    bridge_to_rel = {b: int(assign[i]) for i, b in enumerate(bridges)}

    # Compile D27 identity codes.
    comp = np.zeros((n, n), dtype=np.float64)
    for r in id_rows:
        uniq = np.unique(r[r != 0])
        if len(uniq) > 1:
            comp[np.ix_(uniq, uniq)] += 1.0 / len(uniq)
    np.fill_diagonal(comp, 0.0)
    comp[0, :] = 0.0
    comp[:, 0] = 0.0
    rng = np.random.default_rng(seed)
    codes = rng.normal(size=(n, dim))
    codes /= np.linalg.norm(codes, axis=1, keepdims=True).clip(1e-12)
    codes[0] = 0.0
    active = np.where(comp.sum(axis=1) > 0)[0]
    for _ in range(3):
        for i in active:
            w = comp[i]
            nz = np.nonzero(w)[0]
            sub = codes[nz]
            gram = (sub * w[nz, None]).T @ sub
            _, vecs = np.linalg.eigh(gram)
            codes[i] = vecs[:, 0]
    codes[0] = 0.0

    return terms, w2i, entities, bridge_to_rel, codes, {
        r: [b for b, cid in bridge_to_rel.items() if cid == r][:8] for r in range(k)
    }


def part2_real_text_ectx(name, passages, seed=131):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(passages))
    rng.shuffle(idx)
    cut = max(20, len(passages) // 10)
    train_p = [passages[i] for i in idx[cut:]]
    test_p = [passages[i] for i in idx[:cut]]

    terms, w2i, entities, bridge_to_rel, codes, prev = compile_ectx_corpus(train_p, seed=seed)
    print(f"\n=== Part 2 [{name}] (Burstiness-Guided Entity/Bridge Split) ===")
    print(f"  Discovered {len(entities)} entities, {len(bridge_to_rel)} bridges")
    for r, bs in prev.items():
        print(f"    Cluster {r}: {bs}")

    def parse(clauses):
        typed = [np.zeros((64, 64), dtype=np.float64) for _ in range(4)]
        untyped = np.zeros((64, 64), dtype=np.float64)
        ents, edges = [], []
        for cl in clauses:
            toks = tokenize_words(cl)
            epos = [(i, t) for i, t in enumerate(toks) if t in entities]
            for i, t in enumerate(toks):
                if t in bridge_to_rel:
                    r_id = bridge_to_rel[t]
                    pe = [e for p, e in epos if p < i]
                    ne = [e for p, e in epos if p > i]
                    if pe and ne and pe[-1] != ne[0]:
                        u, v = pe[-1], ne[0]
                        write_pdelta(typed[r_id], codes[w2i[u]], codes[w2i[v]], beta=1.0)
                        write_pdelta(untyped, codes[w2i[u]], codes[w2i[v]], beta=1.0)
                        edges.append((r_id, u, v))
                        for e in (u, v):
                            if e not in ents:
                                ents.append(e)
        return typed, untyped, ents, edges

    ent_pool = sorted(entities)
    un_z, ty_z, tot_r, n_eval = 0, 0, 0, 0
    proj_dir, proj_d4, proj_n = 0, 0, 0

    for text in test_p:
        clauses = split_clauses(text)
        ms_ty, ms_un, ents, edges = parse(clauses)
        if len(ents) < 5 or len(edges) < 5:
            continue
        ents = ents[:10]
        ent_set = set(ents)
        tgt_ents = [str(x) for x in rng.choice([e for e in ent_pool if e not in ent_set], size=len(ents), replace=False)]
        remap = dict(zip(ents, tgt_ents))
        tgt_clauses = [" ".join(remap.get(w, w) for w in tokenize_words(cl)) for cl in clauses]
        mt_ty, mt_un, _, _ = parse(tgt_clauses)

        src_ids = [w2i[w] for w in ents]
        tgt_ids = [w2i[w] for w in tgt_ents]
        tgt_mat = codes[tgt_ids]

        s_un = solve_d4_multi([ms_un], [mt_un], zero_anchor_s0(codes, src_ids, tgt_ids, [ms_un], [mt_un]))
        s_ty = solve_d4_multi(ms_ty, mt_ty, zero_anchor_s0(codes, src_ids, tgt_ids, ms_ty, mt_ty))
        for i in range(len(ents)):
            if int(np.argmax(tgt_mat @ (s_un.T @ codes[src_ids[i]]))) == i:
                un_z += 1
            if int(np.argmax(tgt_mat @ (s_ty.T @ codes[src_ids[i]]))) == i:
                ty_z += 1
        tot_r += len(ents)
        n_eval += 1

        last_r, last_u, last_v = edges[-1]
        if last_u in remap and last_v in remap:
            drop_idx = None
            for ci in range(len(clauses) - 1, -1, -1):
                tw = set(tokenize_words(clauses[ci]))
                if last_u in tw and last_v in tw:
                    drop_idx = ci
                    break
            if drop_idx is not None:
                inc_clauses = tgt_clauses[:drop_idx] + tgt_clauses[drop_idx + 1 :]
                mt_inc_ty, _, _, _ = parse(inc_clauses)
                s_inc = solve_d4_multi(ms_ty, mt_inc_ty, zero_anchor_s0(codes, src_ids, tgt_ids, ms_ty, mt_inc_ty))
                u_t_id = w2i[remap[last_u]]
                v_t_idx = tgt_ents.index(remap[last_v])
                if int(np.argmax(tgt_mat @ (mt_inc_ty[last_r] @ codes[u_t_id]))) == v_t_idx:
                    proj_dir += 1
                if int(np.argmax(tgt_mat @ ((s_inc.T @ ms_ty[last_r] @ s_inc) @ codes[u_t_id]))) == v_t_idx:
                    proj_d4 += 1
                proj_n += 1

    res = {
        "n_entities": len(entities),
        "n_bridges": len(bridge_to_rel),
        "clusters_preview": prev,
        "n_eval": n_eval,
        "zero_anchor_untyped": un_z / max(tot_r, 1),
        "zero_anchor_auto_typed": ty_z / max(tot_r, 1),
        "missing_clause_n": proj_n,
        "missing_clause_direct": proj_dir / max(proj_n, 1),
        "missing_clause_projected": proj_d4 / max(proj_n, 1),
    }
    print(f"  Zero-anchor role acc (n={n_eval}): untyped={res['zero_anchor_untyped']:.1%} | auto_typed={res['zero_anchor_auto_typed']:.1%}")
    print(f"  Missing-clause proj (n={proj_n}): direct={res['missing_clause_direct']:.1%} | projected S^T M_S S={res['missing_clause_projected']:.1%}")
    return res


def main():
    t0 = time.time()
    p1 = part1_littlestories_hard_gate()
    p2_w = part2_real_text_ectx("Whitman (Leaves of Grass)", load_whitman_poems(WHITMAN_PATH), seed=131)
    p2_t = part2_real_text_ectx("Roosevelt (Autobiography)", load_teddy_paragraphs(TEDDY_PATH), seed=132)
    out = {"part1_littlestories_gate": p1, "part2_whitman": p2_w, "part2_roosevelt": p2_t}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
