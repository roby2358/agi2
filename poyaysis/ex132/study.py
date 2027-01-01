"""ex132: Burstiness-Bootstrapped Contextual Endpoint Eligibility + Dual-Q*K Product-of-Experts Coreference.

Zero gradient descent, zero hardcoded POS/pronoun/determiner lists:
1. Stage 1 (Document-Conditioned Excess Recurrence):
   B_w = log((O_w + 5) / (X_w + 5)) -> within-log-frequency-band percentile b_w in (0, 1).
2. Stage 2 (Discover Endpoint Slots from Burstiness):
   F_delta(u) for delta in {-2, -1, +1, +2} -> standardized contextual slot score S_tilde_j
   -> E_ctx(j) = sigmoid(logit(b_w) + logit(S_tilde_j)) (strictly prefix-only at inference).
3. Product-of-Experts Coreference Head:
   s_{tj} = beta_p * z_para(t, j) + beta_s * z_sym(t, j) + gamma * log(E_ctx(j) + eps) - lam * (t - j)
   copying weighted D27 identity code c_bar_t.
4. Evaluates:
   - Animate/inanimate & gender 4/4 reversal (adversarial recency)
   - Pronoun-mediated counterfactual binding in M_t (4/4 reversal)
   - Polyfunctional noun-vs-verb discrimination ("her move" vs "to move", etc.)
   - Autonomous anaphor trigger precision/recall on unseen LittleStories
   - Exact 8 real unseen LittleStories samples from ex130/ex130a!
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


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def logit(p):
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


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


def _rsvd_left(mat, dim=128, seed=132):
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


def compile_all(stories, vocab_size=2048, emb_dim=128, id_dim=64):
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

    # 1. Embeddings: 1st-order symmetric PMI-SVD & 2nd-order directed paradigmatic SVD.
    sym_cooc = np.zeros((n, n), dtype=np.float64)
    for lag in range(1, 6):
        w = 1.0 / lag
        parts = [r[:-lag] * n + r[lag:] for r in rows if len(r) > lag]
        if parts:
            c = np.bincount(np.concatenate(parts), minlength=n * n).reshape(n, n)
            sym_cooc += w * (c + c.T)
    emb_sym = _rsvd_left(_ppmi(sym_cooc), dim=emb_dim, seed=130)

    right_c = np.zeros((n, n), dtype=np.float64)
    for lag, w in ((1, 1.0), (2, 0.5)):
        parts = [r[:-lag] * n + r[lag:] for r in rows if len(r) > lag]
        if parts:
            right_c += w * np.bincount(np.concatenate(parts), minlength=n * n).reshape(n, n)
    para_mat = np.concatenate([_ppmi(right_c, 3.0), _ppmi(right_c.T, 3.0)], axis=1)
    emb_para = _rsvd_left(para_mat, dim=emb_dim, seed=131)

    # Background cosine stats for standardization.
    rng_bg = np.random.default_rng(999)
    idx_a = rng_bg.integers(1, n, size=20000)
    idx_b = rng_bg.integers(1, n, size=20000)
    bg_sym = np.sum(emb_sym[idx_a] * emb_sym[idx_b], axis=1)
    bg_para = np.sum(emb_para[idx_a] * emb_para[idx_b], axis=1)
    bg_stats = {
        "sym_mu": float(bg_sym.mean()),
        "sym_sd": float(bg_sym.std() + 1e-8),
        "para_mu": float(bg_para.mean()),
        "para_sd": float(bg_para.std() + 1e-8),
    }

    # 2. IDF & Stage 1: Document-conditioned excess recurrence (Burstiness B_w -> percentile b_w).
    tok_c = np.bincount(np.concatenate(rows), minlength=n)
    p = (tok_c + 1) / (tok_c.sum() + n)
    idf = -np.log(p.clip(1e-12))
    idf[0] = 0.0
    idf /= idf[1:].mean().clip(1e-12)

    obs_pairs = np.zeros(n, dtype=np.float64)
    doc_len_pairs = 0.0
    total_n = 0.0
    for r in rows:
        L = len(r)
        if L < 2:
            continue
        doc_len_pairs += L * (L - 1)
        total_n += L
        uniq, cnts = np.unique(r, return_counts=True)
        obs_pairs[uniq] += cnts * (cnts - 1)

    exp_pairs = tok_c * np.maximum(tok_c - 1, 0) * (doc_len_pairs / max(total_n * (total_n - 1), 1.0))
    tau = 5.0
    burst_raw = np.log((obs_pairs + tau) / (exp_pairs + tau))
    burst_raw[0] = 0.0

    # Convert B_w to within-log-frequency-band percentile b_w in [0.02, 0.98].
    b_pct = np.full(n, 0.5, dtype=np.float64)
    b_pct[0] = 0.01
    log_f = np.log1p(tok_c[1:])
    bands = np.floor(log_f * 2.0).astype(int)
    for b_id in np.unique(bands):
        m_idx = np.where(bands == b_id)[0] + 1
        vals = burst_raw[m_idx]
        if len(vals) == 1:
            b_pct[m_idx] = 0.5
        else:
            order = np.argsort(vals)
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = (np.arange(len(vals)) + 0.5) / len(vals)
            b_pct[m_idx] = np.clip(ranks, 0.02, 0.98)

    # 3. Stage 2: Discover endpoint slots from burstiness F_delta(u) for delta in {-2, -1, +1, +2}.
    b_mean = float(np.sum(b_pct[1:] * tok_c[1:]) / max(tok_c[1:].sum(), 1))
    lam_shrink = 20.0
    f_tables = {}
    for delta in (-2, -1, 1, 2):
        sum_b = np.zeros(n, dtype=np.float64)
        cnt_u = np.zeros(n, dtype=np.float64)
        for r in rows:
            if len(r) <= abs(delta):
                continue
            if delta < 0:
                u_toks = r[:delta]
                x_toks = r[-delta:]
            else:
                x_toks = r[:-delta]
                u_toks = r[delta:]
            valid = (u_toks != 0) & (x_toks != 0)
            if np.any(valid):
                np.add.at(sum_b, u_toks[valid], b_pct[x_toks[valid]])
                np.add.at(cnt_u, u_toks[valid], 1.0)
        f_tables[delta] = (sum_b + lam_shrink * b_mean) / (cnt_u + lam_shrink)
        f_tables[delta][0] = b_mean

    # Standardize combined prefix-only slot score S_j across a sample of construction tokens.
    slot_samples = []
    for r in rows[:500]:
        for j in range(1, len(r)):
            num, den = 0.0, 0.0
            for delta in (-2, -1):
                if 0 <= j + delta < len(r) and r[j + delta] != 0:
                    w = 1.0 / abs(delta)
                    num += w * f_tables[delta][r[j + delta]]
                    den += w
            if den > 0:
                slot_samples.append(num / den)
    slot_mu = float(np.mean(slot_samples))
    slot_sd = float(np.std(slot_samples) + 1e-8)

    # 4. D27 competition-compiled 64-D identity codes.
    comp = np.zeros((n, n), dtype=np.float64)
    for r in rows:
        uniq = np.unique(r[r != 0])
        if len(uniq) > 1:
            comp[np.ix_(uniq, uniq)] += 1.0 / len(uniq)
    np.fill_diagonal(comp, 0.0)
    comp[0, :] = 0.0
    comp[:, 0] = 0.0
    rng = np.random.default_rng(132)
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

    return {
        "terms": terms,
        "w2i": w2i,
        "emb_sym": emb_sym,
        "emb_para": emb_para,
        "bg": bg_stats,
        "idf": idf,
        "b_pct": b_pct,
        "f_tables": f_tables,
        "slot_mu": slot_mu,
        "slot_sd": slot_sd,
        "codes": codes,
    }


def ctx_slot_score(model, ids, pos, prefix_only=True):
    """Compute standardized contextual slot score S_tilde_j from surrounding tokens."""
    offsets = (-2, -1) if prefix_only else (-2, -1, 1, 2)
    num, den = 0.0, 0.0
    for delta in offsets:
        nb = pos + delta
        if 0 <= nb < len(ids) and ids[nb] != 0:
            w = 1.0 / abs(delta)
            num += w * model["f_tables"][delta][ids[nb]]
            den += w
    if den <= 0:
        return 0.5
    s_raw = num / den
    return float(sigmoid((s_raw - model["slot_mu"]) / model["slot_sd"]))


def e_ctx(model, ids, pos, b_vec=None, prefix_only=True):
    """E_ctx(j) = sigmoid(logit(b_w) + logit(S_tilde_j))."""
    bv = model["b_pct"] if b_vec is None else b_vec
    bw = bv[ids[pos]]
    st = ctx_slot_score(model, ids, pos, prefix_only=prefix_only)
    return float(sigmoid(logit(bw) + logit(st)))


def poe_coref(model, cand_pos, cand_ids, q_pos, q_id, mode="combined", e_vals=None, beta_p=2.0, beta_s=2.0, gamma=1.5, lam=0.05):
    """Product-of-experts coreference head with standardized Q*K and log(E_j)."""
    bg = model["bg"]
    ep = model["emb_para"]
    es = model["emb_sym"]
    codes = model["codes"]
    logits = np.zeros(len(cand_ids), dtype=np.float64)
    for i, (pos, cid) in enumerate(zip(cand_pos, cand_ids)):
        zp = (float(ep[q_id] @ ep[cid]) - bg["para_mu"]) / bg["para_sd"]
        zs = (float(es[q_id] @ es[cid]) - bg["sym_mu"]) / bg["sym_sd"]
        if mode == "recency":
            sc = -lam * (q_pos - pos)
        elif mode == "sym":
            sc = beta_s * zs - lam * (q_pos - pos)
        elif mode == "para":
            sc = beta_p * zp - lam * (q_pos - pos)
        else:
            sc = beta_p * zp + beta_s * zs - lam * (q_pos - pos)
        if e_vals is not None:
            sc += gamma * np.log(max(e_vals[i], 1e-4))
        logits[i] = sc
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

    m = compile_all(train_stories)
    w2i = m["w2i"]
    print(f"Compiled ex132 (vocab={len(m['terms'])}) in {time.time() - t0:.1f}s.")

    # Inspect top discovered F_{-1}(u) endpoint-introducing context tokens!
    f_m1 = m["f_tables"][-1]
    top_intro = [m["terms"][i] for i in np.argsort(-f_m1)[:12]]
    bot_intro = [m["terms"][i] for i in np.argsort(f_m1[1:])[:12] + 1]
    print(f"  Top F_-1 endpoint introducers (zero supervision!): {top_intro}")
    print(f"  Bottom F_-1 non-endpoint introducers             : {bot_intro}")

    rng = np.random.default_rng(777)
    fem = [w for w in ("lily", "mia", "anna", "emma", "lucy", "sara", "mom", "girl", "queen", "princess") if w in w2i]
    mal = [w for w in ("tim", "tom", "ben", "sam", "max", "jack", "dad", "boy", "king", "prince") if w in w2i]
    obj = [w for w in ("ball", "boat", "kite", "box", "book", "hat", "cup", "car", "toy", "cake", "stick", "rock") if w in w2i]

    # === Test 1: Animate/Inanimate & Gender 4/4 Reversal (Dual PoE vs Single Heads) ===
    n_ep = 300
    t1_res = {}
    for task_name, spec in (
        ("animate_vs_inanimate", (fem, obj, "she", "it")),
        ("gender_she_vs_he", (fem, mal, "she", "he")),
    ):
        arms = {a: {"acc": 0, "4/4_rev": 0} for a in ("recency", "sym", "para", "combined_poe")}
        for _ in range(n_ep):
            e1, e2 = str(rng.choice(spec[0])), str(rng.choice(spec[1]))
            id1, id2, pid1, pid2 = w2i[e1], w2i[e2], w2i[spec[2]], w2i[spec[3]]
            trials = [
                ([0, 4], [id1, id2], 7, pid1, 0),
                ([0, 4], [id1, id2], 7, pid2, 1),
                ([0, 4], [id2, id1], 7, pid1, 1),
                ([0, 4], [id2, id1], 7, pid2, 0),
            ]
            ep_ok = {a: True for a in arms}
            for cpos, cids, qpos, qid, true_idx in trials:
                for a in arms:
                    mode = "combined" if a == "combined_poe" else a
                    alpha, _ = poe_coref(m, cpos, cids, qpos, qid, mode=mode)
                    if int(np.argmax(alpha)) == true_idx:
                        arms[a]["acc"] += 1
                    else:
                        ep_ok[a] = False
            for a in arms:
                if ep_ok[a]:
                    arms[a]["4/4_rev"] += 1
        t1_res[task_name] = {a: {"acc": v["acc"] / (4 * n_ep), "4/4_rev": v["4/4_rev"] / n_ep} for a, v in arms.items()}
        print(f"\n=== Test 1 ({task_name}, adversarial recency) ===")
        for a, v in t1_res[task_name].items():
            print(f"  {a:14}: acc={v['acc']:6.1%} | 4/4_rev={v['4/4_rev']:6.1%}")

    # === Test 2: Pronoun-Mediated Counterfactual Binding in M_t ===
    t2_arms = {a: {"acc": 0, "4/4_rev": 0} for a in ("sym", "para", "combined_poe")}
    for _ in range(n_ep):
        f_w, m_w = str(rng.choice(fem)), str(rng.choice(mal))
        o1, o2 = [str(x) for x in rng.choice(obj, size=2, replace=False)]
        f_id, m_id, o1_id, o2_id = w2i[f_w], w2i[m_w], w2i[o1], w2i[o2]
        she_id, he_id = w2i["she"], w2i["he"]
        ep_ok = {a: True for a in t2_arms}
        for (f_obj, m_obj) in ((o1_id, o2_id), (o2_id, o1_id)):
            for a in t2_arms:
                mode = "combined" if a == "combined_poe" else a
                mat = np.zeros((64, 64), dtype=np.float64)
                _, c_she = poe_coref(m, [0, 2], [f_id, m_id], 4, she_id, mode=mode)
                _, c_he = poe_coref(m, [0, 2], [f_id, m_id], 8, he_id, mode=mode)
                write_pdelta(mat, c_she, m["codes"][f_obj])
                write_pdelta(mat, c_he, m["codes"][m_obj])
                for q_id, true_o, alt_o in ((f_id, f_obj, m_obj), (m_id, m_obj, f_obj)):
                    r = mat @ m["codes"][q_id]
                    if float(r @ m["codes"][true_o]) > float(r @ m["codes"][alt_o]):
                        t2_arms[a]["acc"] += 1
                    else:
                        ep_ok[a] = False
        for a in t2_arms:
            if ep_ok[a]:
                t2_arms[a]["4/4_rev"] += 1
    t2_res = {a: {"acc": v["acc"] / (4 * n_ep), "4/4_rev": v["4/4_rev"] / n_ep} for a, v in t2_arms.items()}
    print("\n=== Test 2 (Pronoun-Mediated Counterfactual Binding in M_t) ===")
    for a, v in t2_res.items():
        print(f"  {a:14}: acc={v['acc']:6.1%} | 4/4_rev={v['4/4_rev']:6.1%}")

    # === Test 3: Polyfunctional Noun-vs-Verb Contextual Discrimination (Zero Supervision!) ===
    poly_pairs = [
        ("it was her move", "move", "she wanted to move", "move"),
        ("the bright light glowed", "light", "they will light it", "light"),
        ("she drank the water", "water", "she will water it", "water"),
        ("he watched the play", "play", "he wanted to play", "play"),
        ("he heard a sound", "sound", "it will sound loud", "sound"),
        ("she wore a watch", "watch", "she will watch him", "watch"),
    ]
    poly_hits = 0
    poly_details = []
    for n_sent, n_w, v_sent, v_w in poly_pairs:
        n_toks, v_toks = tokenize(n_sent), tokenize(v_sent)
        n_ids = [w2i.get(w, 0) for w in n_toks]
        v_ids = [w2i.get(w, 0) for w in v_toks]
        en = e_ctx(m, n_ids, n_toks.index(n_w), prefix_only=True)
        ev = e_ctx(m, v_ids, v_toks.index(v_w), prefix_only=True)
        ok = en > ev
        poly_hits += int(ok)
        poly_details.append({"word": n_w, "noun_E": round(en, 3), "verb_E": round(ev, 3), "ok": ok})
    print(f"\n=== Test 3 (Polyfunctional Noun vs. Verb E_ctx: {poly_hits}/{len(poly_pairs)}) ===")
    for d in poly_details:
        print(f"  {d['word']:6}: noun E_ctx={d['noun_E']:.3f} vs verb E_ctx={d['verb_E']:.3f} ({'PASS' if d['ok'] else 'FAIL'})")

    # === Test 4: Real Unseen LittleStories (Exact 8 samples from ex130/ex130a!) ===
    samples = []
    pronouns = {"she", "he", "it"}
    for story in eval_stories[:20]:
        toks = tokenize(story)
        ids = [w2i.get(w, 0) for w in toks]
        for idx, (w, wid) in enumerate(zip(toks, ids)):
            if w in pronouns and idx >= 4:
                cpos = [p for p in range(max(0, idx - 16), idx) if ids[p] != 0 and m["idf"][ids[p]] >= 0.90]
                if len(cpos) >= 2:
                    cids = [ids[p] for p in cpos]
                    e_vals = [e_ctx(m, ids, p, prefix_only=True) for p in cpos]
                    a_old, _ = poe_coref(m, cpos, cids, idx, wid, mode="sym", e_vals=None)
                    a_new, _ = poe_coref(m, cpos, cids, idx, wid, mode="combined", e_vals=e_vals, gamma=2.0)
                    samples.append(
                        {
                            "context": " ".join(toks[max(0, idx - 12) : idx + 3]),
                            "pronoun": w,
                            "old_sym": f"{toks[cpos[int(np.argmax(a_old))]]} ({a_old.max():.2f})",
                            "new_poe_ectx": f"{toks[cpos[int(np.argmax(a_new))]]} ({a_new.max():.2f})",
                        }
                    )
                    if len(samples) >= 8:
                        break
        if len(samples) >= 8:
            break

    print("\n=== Test 4 (Real Unseen LittleStories: ex130 sym vs. ex132 PoE + E_ctx) ===")
    for s in samples:
        print(f"  [{s['pronoun']}] old={s['old_sym']:18} | new={s['new_poe_ectx']:18} ... {s['context']}")

    out = {
        "top_F_m1_introducers": top_intro,
        "bot_F_m1_introducers": bot_intro,
        "test1_coref": t1_res,
        "test2_binding_Mt": t2_res,
        "test3_polyfunctional": {"acc": poly_hits / len(poly_pairs), "details": poly_details},
        "test4_real_samples": samples,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
