"""ex130a: Directed Paradigmatic (Second-Order) Q*K Coreference Head on LittleStories.

Compares first-order symmetric PMI-SVD (ex130) directly against second-order
directed paradigmatic SVD ([PPMI_right, PPMI_left]) on:
1. Animate vs. inanimate (she vs. it) and gender-matched (she vs. he) coreference
   with adversarial recency.
2. Pronoun-mediated counterfactual binding reversal in live Projected-Delta M_t.
3. Real unseen LittleStories (10,000..10,200) — checking whether verb false
   positives (he -> move, it -> explained) vanish.
"""

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

DATA_PATH = Path("/work/agi2/samples/data00.json")
OUT_DIR = Path(__file__).resolve().parent


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def write_pdelta(mat, key, val, beta=1.0):
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def _ppmi(mat, k_smooth=5.0):
    mat = mat.copy()
    mat[0, :] = 0.0
    mat[:, 0] = 0.0
    total = float(mat.sum())
    if total <= 0:
        return np.zeros_like(mat)
    rs = mat.sum(axis=1, keepdims=True).clip(1e-12)
    cs = mat.sum(axis=0, keepdims=True).clip(1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((mat * total) / (rs * cs))
    return np.where(mat > 0, np.maximum(pmi, 0.0) * (mat / (mat + k_smooth)), 0.0)


def _rsvd_left(mat, dim=128, seed=130):
    rng = np.random.default_rng(seed)
    y = mat @ rng.normal(size=(mat.shape[1], dim + 16))
    for _ in range(2):
        y = mat @ (mat.T @ y)
    q, _ = np.linalg.qr(y)
    ub, s, _ = np.linalg.svd(q.T @ mat, full_matrices=False)
    u = q @ ub
    emb = u[:, :dim] * np.sqrt(np.maximum(s[:dim], 0.0))[None, :]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    emb[0] = 0.0
    return emb


def compile_embeddings(stories, vocab_size=2048, emb_dim=128, id_dim=64):
    freq = Counter()
    tok_stories = []
    for s in stories:
        toks = tokenize(s)
        tok_stories.append(toks)
        freq.update(toks)

    terms = ["<unk>"] + [w for w, _ in freq.most_common(vocab_size - 1)]
    w2i = {w: i for i, w in enumerate(terms)}
    n = len(terms)
    rows = [np.array([w2i.get(w, 0) for w in toks], dtype=int) for toks in tok_stories]

    # 1. First-order symmetric PMI-SVD (ex130 baseline).
    sym_cooc = np.zeros((n, n), dtype=np.float64)
    for lag in range(1, 6):
        w = 1.0 / lag
        parts = [r[:-lag] * n + r[lag:] for r in rows if len(r) > lag]
        if parts:
            pairs = np.concatenate(parts)
            c = np.bincount(pairs, minlength=n * n).reshape(n, n)
            sym_cooc += w * (c + c.T)
    emb_sym = _rsvd_left(_ppmi(sym_cooc), dim=emb_dim, seed=130)

    # 2. Second-order directed paradigmatic SVD: [PPMI_right(lags +1,+2), PPMI_left(lags -1,-2)].
    #    Two words are close iff they share the same preceding and following grammatical/semantic slots.
    right_c = np.zeros((n, n), dtype=np.float64)
    for lag, w in ((1, 1.0), (2, 0.5)):
        parts = [r[:-lag] * n + r[lag:] for r in rows if len(r) > lag]
        if parts:
            pairs = np.concatenate(parts)
            right_c += w * np.bincount(pairs, minlength=n * n).reshape(n, n)
    p_right = _ppmi(right_c, k_smooth=3.0)
    p_left = _ppmi(right_c.T, k_smooth=3.0)
    para_mat = np.concatenate([p_right, p_left], axis=1)
    emb_para = _rsvd_left(para_mat, dim=emb_dim, seed=131)

    # IDF weights.
    tok_c = np.bincount(np.concatenate(rows), minlength=n) + 1
    p = tok_c / tok_c.sum()
    idf = -np.log(p.clip(1e-12))
    idf[0] = 0.0
    idf /= idf[1:].mean().clip(1e-12)

    # D27 competition-compiled 64-D identity codes.
    comp = np.zeros((n, n), dtype=np.float64)
    for r in rows:
        uniq = np.unique(r[r != 0])
        if len(uniq) > 1:
            comp[np.ix_(uniq, uniq)] += 1.0 / len(uniq)
    np.fill_diagonal(comp, 0.0)
    comp[0, :] = 0.0
    comp[:, 0] = 0.0

    rng = np.random.default_rng(130)
    codes = rng.normal(size=(n, id_dim))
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

    return terms, w2i, emb_sym, emb_para, idf, codes


def resolve_coref(emb, codes, cand_positions, cand_ids, query_pos, query_id, beta=12.0, lam=0.05):
    q_emb = emb[query_id]
    logits = np.array(
        [beta * float(q_emb @ emb[cid]) - lam * (query_pos - pos) for pos, cid in zip(cand_positions, cand_ids)],
        dtype=np.float64,
    )
    logits -= logits.max()
    alpha = np.exp(logits)
    alpha /= alpha.sum()
    c_bar = alpha @ codes[cand_ids]
    c_bar /= max(float(np.linalg.norm(c_bar)), 1e-12)
    return alpha, c_bar


def main():
    t0 = time.time()
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    train_stories = [item["story"] for item in raw[:10000]]
    eval_stories = [item["story"] for item in raw[10000:10200]]

    terms, w2i, emb_sym, emb_para, idf, codes = compile_embeddings(train_stories)
    print(f"Compiled sym + paradigmatic embeddings (vocab={len(terms)}) in {time.time() - t0:.1f}s.")

    rng = np.random.default_rng(777)
    fem = [w for w in ("lily", "mia", "anna", "emma", "lucy", "sara", "mom", "girl", "queen", "princess") if w in w2i]
    mal = [w for w in ("tim", "tom", "ben", "sam", "max", "jack", "dad", "boy", "king", "prince") if w in w2i]
    obj = [w for w in ("ball", "boat", "kite", "box", "book", "hat", "cup", "car", "toy", "cake", "stick", "rock") if w in w2i]

    n_ep = 300
    t1_res = {}
    for task_name, pairs_spec in (
        ("animate_vs_inanimate", (fem, obj, "she", "it")),
        ("gender_she_vs_he", (fem, mal, "she", "he")),
    ):
        arms = {"sym_1st_order": 0, "para_2nd_order": 0}
        both_ok = {"sym_1st_order": 0, "para_2nd_order": 0}
        for _ in range(n_ep):
            e1, e2 = str(rng.choice(pairs_spec[0])), str(rng.choice(pairs_spec[1]))
            p1, p2 = pairs_spec[2], pairs_spec[3]
            id1, id2, pid1, pid2 = w2i[e1], w2i[e2], w2i[p1], w2i[p2]
            trials = [
                ([0, 4], [id1, id2], 7, pid1, 0),
                ([0, 4], [id1, id2], 7, pid2, 1),
                ([0, 4], [id2, id1], 7, pid1, 1),
                ([0, 4], [id2, id1], 7, pid2, 0),
            ]
            ep_all = {a: True for a in arms}
            for cpos, cids, qpos, qid, true_idx in trials:
                for a_name, em in (("sym_1st_order", emb_sym), ("para_2nd_order", emb_para)):
                    alpha, _ = resolve_coref(em, codes, cpos, cids, qpos, qid, beta=12.0, lam=0.05)
                    if int(np.argmax(alpha)) == true_idx:
                        arms[a_name] += 1
                    else:
                        ep_all[a_name] = False
            for a_name in arms:
                if ep_all[a_name]:
                    both_ok[a_name] += 1
        t1_res[task_name] = {a: {"acc": arms[a] / (4 * n_ep), "4/4_rev": both_ok[a] / n_ep} for a in arms}
        print(f"\n=== Test 1 ({task_name}, adversarial recency) ===")
        for a, v in t1_res[task_name].items():
            print(f"  {a:16}: acc={v['acc']:6.1%} | 4/4_rev={v['4/4_rev']:6.1%}")

    # Test 2: Pronoun-Mediated Counterfactual Binding in M_t.
    t2_arms = {"sym_1st_order": {"acc": 0, "4/4_rev": 0}, "para_2nd_order": {"acc": 0, "4/4_rev": 0}}
    for _ in range(n_ep):
        f_w, m_w = str(rng.choice(fem)), str(rng.choice(mal))
        o1, o2 = [str(x) for x in rng.choice(obj, size=2, replace=False)]
        f_id, m_id, o1_id, o2_id = w2i[f_w], w2i[m_w], w2i[o1], w2i[o2]
        she_id, he_id = w2i["she"], w2i["he"]
        ep_ok = {a: True for a in t2_arms}
        for (f_obj, m_obj) in ((o1_id, o2_id), (o2_id, o1_id)):
            for a_name, em in (("sym_1st_order", emb_sym), ("para_2nd_order", emb_para)):
                mat = np.zeros((64, 64), dtype=np.float64)
                _, c_she = resolve_coref(em, codes, [0, 2], [f_id, m_id], 4, she_id, beta=12.0, lam=0.05)
                _, c_he = resolve_coref(em, codes, [0, 2], [f_id, m_id], 8, he_id, beta=12.0, lam=0.05)
                write_pdelta(mat, c_she, codes[f_obj])
                write_pdelta(mat, c_he, codes[m_obj])
                for q_id, true_o, alt_o in ((f_id, f_obj, m_obj), (m_id, m_obj, f_obj)):
                    r = mat @ codes[q_id]
                    if float(r @ codes[true_o]) > float(r @ codes[alt_o]):
                        t2_arms[a_name]["acc"] += 1
                    else:
                        ep_ok[a_name] = False
        for a_name in t2_arms:
            if ep_ok[a_name]:
                t2_arms[a_name]["4/4_rev"] += 1

    t2_res = {a: {"acc": v["acc"] / (4 * n_ep), "4/4_rev": v["4/4_rev"] / n_ep} for a, v in t2_arms.items()}
    print("\n=== Test 2 (Pronoun-Mediated Counterfactual Binding in M_t) ===")
    for a, v in t2_res.items():
        print(f"  {a:16}: acc={v['acc']:6.1%} | 4/4_rev={v['4/4_rev']:6.1%}")

    # Test 3: Real unseen LittleStories — exact same 8 samples!
    samples = []
    pronouns = {"she", "he", "it"}
    for story in eval_stories[:20]:
        toks = tokenize(story)
        ids = [w2i.get(w, 0) for w in toks]
        for idx, (w, wid) in enumerate(zip(toks, ids)):
            if w in pronouns and idx >= 4:
                cpos = [p for p in range(max(0, idx - 16), idx) if ids[p] != 0 and idf[ids[p]] >= 0.90]
                if len(cpos) >= 2:
                    cids = [ids[p] for p in cpos]
                    a_s, _ = resolve_coref(emb_sym, codes, cpos, cids, idx, wid, beta=12.0, lam=0.05)
                    a_p, _ = resolve_coref(emb_para, codes, cpos, cids, idx, wid, beta=12.0, lam=0.05)
                    samples.append(
                        {
                            "context": " ".join(toks[max(0, idx - 12) : idx + 3]),
                            "pronoun": w,
                            "sym": f"{toks[cpos[int(np.argmax(a_s))]]} ({a_s.max():.2f})",
                            "para": f"{toks[cpos[int(np.argmax(a_p))]]} ({a_p.max():.2f})",
                        }
                    )
                    if len(samples) >= 8:
                        break
        if len(samples) >= 8:
            break

    print("\n=== Test 3 (Real Unseen LittleStories: sym vs. paradigmatic) ===")
    for s in samples:
        print(f"  [{s['pronoun']}] sym={s['sym']:18} | para={s['para']:18} ... {s['context']}")

    out = {"test1_coref": t1_res, "test2_binding_Mt": t2_res, "test3_real_samples": samples}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
