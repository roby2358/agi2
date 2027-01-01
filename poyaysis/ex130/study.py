"""ex130: Zero-Gradient Language-Agnostic Coreference Head & Contextual Routing on LittleStories.

Zero gradient descent, zero hardcoded pronoun tables:
1. Compiles 128-D PMI-SVD semantic embeddings and 64-D D27 identity codes
   directly from 10,000 real LittleStories (samples/data00.json).
2. Tests calculated coreference (alpha_s = softmax(beta * (e_t . e_s) - lam * (t - s)),
   copying weighted D27 identity code c_bar_t) on:
   - Test 1: Animate vs. inanimate (she/he vs. it) and gender-matched (she vs. he)
     coreference with adversarial recency (300 paired episodes each).
   - Test 2: Pronoun-mediated counterfactual binding reversal in live Projected-Delta
     memory M_t (adjacent chaining vs. calculated coreference routing).
   - Test 3: Qualitative inspection on real unseen LittleStories (10,000..10,200).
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


def compile_littlestories(stories, vocab_size=2048, emb_dim=128, id_dim=64):
    """Compile PMI-SVD semantic embeddings and D27 identity codes from raw LittleStories."""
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

    # 1. Symmetric context co-occurrence (lags 1..5) for distributional PMI-SVD.
    cooc = np.zeros((n, n), dtype=np.float64)
    for lag in range(1, 6):
        w = 1.0 / lag
        parts = [r[:-lag] * n + r[lag:] for r in rows if len(r) > lag]
        if parts:
            pairs = np.concatenate(parts)
            c = np.bincount(pairs, minlength=n * n).reshape(n, n)
            cooc += w * (c + c.T)
    cooc[0, :] = 0.0
    cooc[:, 0] = 0.0
    total = float(cooc.sum())
    rs = cooc.sum(axis=1, keepdims=True).clip(1e-12)
    cs = cooc.sum(axis=0, keepdims=True).clip(1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((cooc * total) / (rs * cs))
    ppmi = np.where(cooc > 0, np.maximum(pmi, 0.0) * (cooc / (cooc + 5.0)), 0.0)

    # Randomized SVD for fast 128-D semantic embeddings.
    rng = np.random.default_rng(130)
    y = ppmi @ rng.normal(size=(n, emb_dim + 16))
    for _ in range(2):
        y = ppmi @ (ppmi.T @ y)
    q, _ = np.linalg.qr(y)
    ub, s, _ = np.linalg.svd(q.T @ ppmi, full_matrices=False)
    u = q @ ub
    emb = u[:, :emb_dim] * np.sqrt(np.maximum(s[:emb_dim], 0.0))[None, :]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    emb[0] = 0.0

    # IDF weights.
    tok_c = np.bincount(np.concatenate(rows), minlength=n) + 1
    p = tok_c / tok_c.sum()
    idf = -np.log(p.clip(1e-12))
    idf[0] = 0.0
    idf /= idf[1:].mean().clip(1e-12)

    # 2. D27 competition-compiled 64-D identity codes.
    comp = np.zeros((n, n), dtype=np.float64)
    for r in rows:
        uniq = np.unique(r[r != 0])
        if len(uniq) > 1:
            comp[np.ix_(uniq, uniq)] += 1.0 / len(uniq)
    np.fill_diagonal(comp, 0.0)
    comp[0, :] = 0.0
    comp[:, 0] = 0.0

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

    return terms, w2i, emb, idf, codes


def resolve_coref(emb, codes, cand_positions, cand_ids, query_pos, query_id, beta=12.0, lam=0.05):
    """Calculated coreference head: softmax(beta * (e_q . e_s) - lam * (t - s)) -> D27 V copy."""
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
    print("Loading 10,000 LittleStories from samples/data00.json...")
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    train_stories = [item["story"] for item in raw[:10000]]
    eval_stories = [item["story"] for item in raw[10000:10200]]

    print("Compiling 128-D PMI-SVD embeddings and 64-D D27 identity codes (zero gradients)...")
    terms, w2i, emb, idf, codes = compile_littlestories(train_stories)
    print(f"Compiled vocab={len(terms)} in {time.time() - t0:.1f}s.")

    # Shuffled embedding control.
    rng = np.random.default_rng(777)
    shuf_emb = emb.copy()
    perm = rng.permutation(len(emb) - 1) + 1
    shuf_emb[1:] = emb[perm]

    # Pick real female names, male names, and inanimate objects present in LittleStories vocab.
    fem = [w for w in ("lily", "mia", "anna", "emma", "lucy", "sara", "mom", "girl", "queen", "princess") if w in w2i]
    mal = [w for w in ("tim", "tom", "ben", "sam", "max", "jack", "dad", "boy", "king", "prince") if w in w2i]
    obj = [w for w in ("ball", "boat", "kite", "box", "book", "hat", "cup", "car", "toy", "cake", "stick", "rock") if w in w2i]
    print(f"Vocab pools: fem={len(fem)}, mal={len(mal)}, obj={len(obj)}")

    # === Test 1: Pronoun Coreference with Adversarial Recency ===
    n_ep = 300
    t1_res = {}
    for task_name, pairs_spec in (
        ("animate_vs_inanimate", (fem, obj, "she", "it")),
        ("gender_she_vs_he", (fem, mal, "she", "he")),
    ):
        arms = {"A_recency_only": 0, "B_pmi_coref": 0, "C_shuffled_emb": 0}
        both_ok = {"A_recency_only": 0, "B_pmi_coref": 0, "C_shuffled_emb": 0}
        for _ in range(n_ep):
            e1 = str(rng.choice(pairs_spec[0]))
            e2 = str(rng.choice(pairs_spec[1]))
            p1, p2 = pairs_spec[2], pairs_spec[3]
            id1, id2, pid1, pid2 = w2i[e1], w2i[e2], w2i[p1], w2i[p2]

            # Counterfactual order: in half the trials, the true antecedent is FARTHER (pos 0 vs pos 4)!
            trials = [
                ([0, 4], [id1, id2], 7, pid1, 0),  # true is farther (adversarial recency!)
                ([0, 4], [id1, id2], 7, pid2, 1),  # true is closer
                ([0, 4], [id2, id1], 7, pid1, 1),  # swapped order
                ([0, 4], [id2, id1], 7, pid2, 0),  # swapped order (adversarial recency!)
            ]
            ep_all = {a: True for a in arms}
            for cpos, cids, qpos, qid, true_idx in trials:
                for a_name, em, beta in (
                    ("A_recency_only", emb, 0.0),
                    ("B_pmi_coref", emb, 12.0),
                    ("C_shuffled_emb", shuf_emb, 12.0),
                ):
                    alpha, _ = resolve_coref(em, codes, cpos, cids, qpos, qid, beta=beta, lam=0.05)
                    if int(np.argmax(alpha)) == true_idx:
                        arms[a_name] += 1
                    else:
                        ep_all[a_name] = False
            for a_name in arms:
                if ep_all[a_name]:
                    both_ok[a_name] += 1

        t1_res[task_name] = {
            a: {"acc": arms[a] / (4 * n_ep), "4/4_rev": both_ok[a] / n_ep} for a in arms
        }
        print(f"\n=== Test 1 ({task_name}, 300 paired episodes, adversarial recency) ===")
        for a, v in t1_res[task_name].items():
            print(f"  {a:16}: acc={v['acc']:6.1%} | 4/4_rev={v['4/4_rev']:6.1%}")

    # === Test 2: Counterfactual Binding Reversal in Projected-Delta M_t with Pronouns ===
    # Story: "[Fem] met [Mal]. She found the [Obj1]. He found the [Obj2]."
    # Query M_t with c_Fem (target: Obj1) and c_Mal (target: Obj2), then swap Obj1 <-> Obj2.
    t2_arms = {"A_adjacent_chaining": {"acc": 0, "4/4_rev": 0}, "B_coref_routed_Mt": {"acc": 0, "4/4_rev": 0}}
    for _ in range(n_ep):
        f_w = str(rng.choice(fem))
        m_w = str(rng.choice(mal))
        o1, o2 = [str(x) for x in rng.choice(obj, size=2, replace=False)]
        f_id, m_id, o1_id, o2_id = w2i[f_w], w2i[m_w], w2i[o1], w2i[o2]
        she_id, he_id = w2i["she"], w2i["he"]

        ep_ok = {a: True for a in t2_arms}
        for (f_obj, m_obj) in ((o1_id, o2_id), (o2_id, o1_id)):
            # Arm A: Adjacent content chaining (writes she->f_obj, he->m_obj; f_id and m_id never linked to objects!)
            mat_adj = np.zeros((64, 64), dtype=np.float64)
            write_pdelta(mat_adj, codes[f_id], codes[m_id])
            write_pdelta(mat_adj, codes[she_id], codes[f_obj])
            write_pdelta(mat_adj, codes[he_id], codes[m_obj])

            # Arm B: Calculated coreference routing (resolves she -> c_bar_she, he -> c_bar_he, writes into M_t!)
            mat_cor = np.zeros((64, 64), dtype=np.float64)
            _, c_she = resolve_coref(emb, codes, [0, 2], [f_id, m_id], 4, she_id, beta=12.0, lam=0.05)
            _, c_he = resolve_coref(emb, codes, [0, 2], [f_id, m_id], 8, he_id, beta=12.0, lam=0.05)
            write_pdelta(mat_cor, c_she, codes[f_obj])
            write_pdelta(mat_cor, c_he, codes[m_obj])

            for a_name, mat in (("A_adjacent_chaining", mat_adj), ("B_coref_routed_Mt", mat_cor)):
                for q_id, true_o, alt_o in ((f_id, f_obj, m_obj), (m_id, m_obj, f_obj)):
                    r = mat @ codes[q_id]
                    if float(r @ codes[true_o]) > float(r @ codes[alt_o]):
                        t2_arms[a_name]["acc"] += 1
                    else:
                        ep_ok[a_name] = False
        for a_name in t2_arms:
            if ep_ok[a_name]:
                t2_arms[a_name]["4/4_rev"] += 1

    t2_res = {
        a: {"acc": v["acc"] / (4 * n_ep), "4/4_rev": v["4/4_rev"] / n_ep} for a, v in t2_arms.items()
    }
    print("\n=== Test 2 (Pronoun-Mediated Counterfactual Binding in M_t, 300 paired episodes) ===")
    for a, v in t2_res.items():
        print(f"  {a:20}: acc={v['acc']:6.1%} | 4/4_rev={v['4/4_rev']:6.1%}")

    # === Test 3: Qualitative inspection on real unseen LittleStories ===
    samples = []
    pronouns = {"she", "he", "it"}
    for story in eval_stories[:20]:
        toks = tokenize(story)
        ids = [w2i.get(w, 0) for w in toks]
        for idx, (w, wid) in enumerate(zip(toks, ids)):
            if w in pronouns and idx >= 4:
                # Candidate high-IDF entities in the preceding 16 tokens.
                cpos = [p for p in range(max(0, idx - 16), idx) if ids[p] != 0 and idf[ids[p]] >= 0.90]
                if len(cpos) >= 2:
                    cids = [ids[p] for p in cpos]
                    alpha, _ = resolve_coref(emb, codes, cpos, cids, idx, wid, beta=12.0, lam=0.05)
                    best_p = cpos[int(np.argmax(alpha))]
                    samples.append(
                        {
                            "context": " ".join(toks[max(0, idx - 12) : idx + 3]),
                            "pronoun": w,
                            "resolved": toks[best_p],
                            "conf": round(float(alpha.max()), 3),
                        }
                    )
                    if len(samples) >= 8:
                        break
        if len(samples) >= 8:
            break

    print("\n=== Test 3 (Real Unseen LittleStories Pronoun Resolution Samples) ===")
    for s in samples:
        print(f"  [{s['pronoun']} -> {s['resolved']} ({s['conf']:.2f})] ... {s['context']}")

    out = {"test1_coref": t1_res, "test2_binding_Mt": t2_res, "test3_real_samples": samples}
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
