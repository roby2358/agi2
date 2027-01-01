"""ex132a: Entropy-Gated Dual-Q*K Coreference (Paradigmatic Gate -> Symmetric Tie-Breaker).

Replaces the flat 50/50 PoE sum from ex132 with entropy-gated arbitration:
  1. Compute structural role distribution p_para = softmax(beta_p * z_para + gamma * log E_ctx - lam * dt).
  2. Measure normalized uncertainty u_para = H(p_para) / log(|C|) in [0, 1].
  3. Open the 1st-order symmetric head proportionally to u_para:
       s_{tj} = beta_p * z_para + (u_para * beta_s) * z_sym + gamma * log(E_ctx) - lam * dt.
When para is certain (animate vs. inanimate), sym stays quiet; when para is
uncertain (gender tie: Lily vs. Ben), sym opens up to break the tie.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study import DATA_PATH, compile_all, e_ctx, poe_coref, tokenize, write_pdelta

OUT_DIR = Path(__file__).resolve().parent


def gated_coref(model, cand_pos, cand_ids, q_pos, q_id, e_vals=None, beta_p=2.5, beta_s=3.5, gamma=2.0, lam=0.05):
    """Entropy-gated dual-Q*K: para + E_ctx gates, sym breaks structural ties."""
    bg = model["bg"]
    ep = model["emb_para"]
    es = model["emb_sym"]
    codes = model["codes"]
    k = len(cand_ids)

    zp = np.array([(float(ep[q_id] @ ep[cid]) - bg["para_mu"]) / bg["para_sd"] for cid in cand_ids])
    zs = np.array([(float(es[q_id] @ es[cid]) - bg["sym_mu"]) / bg["sym_sd"] for cid in cand_ids])
    dt = np.array([q_pos - pos for pos in cand_pos], dtype=np.float64)
    e_term = gamma * np.log(np.maximum(e_vals, 1e-4)) if e_vals is not None else 0.0

    # Stage 1: Paradigmatic + E_ctx structural distribution and its normalized entropy u_para.
    l_para = beta_p * zp + e_term - lam * dt
    l_para_s = l_para - l_para.max()
    p_para = np.exp(l_para_s)
    p_para /= p_para.sum()
    if k > 1:
        u_para = float(-np.sum(p_para * np.log(np.clip(p_para, 1e-12, 1.0))) / np.log(k))
    else:
        u_para = 0.0

    # Stage 2: Entropy-gated symmetric tie-breaker.
    logits = l_para + (u_para * beta_s) * zs
    logits -= logits.max()
    alpha = np.exp(logits)
    alpha /= alpha.sum()
    c_bar = alpha @ codes[cand_ids]
    c_bar /= max(float(np.linalg.norm(c_bar)), 1e-12)
    return alpha, c_bar, u_para


def main():
    t0 = time.time()
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    train_stories = [item["story"] for item in raw[:10000]]
    eval_stories = [item["story"] for item in raw[10000:10200]]

    m = compile_all(train_stories)
    w2i = m["w2i"]
    rng = np.random.default_rng(777)

    fem = [w for w in ("lily", "mia", "anna", "emma", "lucy", "sara", "mom", "girl", "queen", "princess") if w in w2i]
    mal = [w for w in ("tim", "tom", "ben", "sam", "max", "jack", "dad", "boy", "king", "prince") if w in w2i]
    obj = [w for w in ("ball", "boat", "kite", "box", "book", "hat", "cup", "car", "toy", "cake", "stick", "rock") if w in w2i]

    n_ep = 300
    t1_res = {}
    for task_name, spec in (
        ("animate_vs_inanimate", (fem, obj, "she", "it")),
        ("gender_she_vs_he", (fem, mal, "she", "he")),
    ):
        arms = {a: {"acc": 0, "4/4_rev": 0} for a in ("sym", "para", "flat_poe", "entropy_gated")}
        u_sum = 0.0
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
                    if a == "entropy_gated":
                        alpha, _, u_p = gated_coref(m, cpos, cids, qpos, qid)
                        u_sum += u_p
                    else:
                        mode = "combined" if a == "flat_poe" else a
                        alpha, _ = poe_coref(m, cpos, cids, qpos, qid, mode=mode)
                    if int(np.argmax(alpha)) == true_idx:
                        arms[a]["acc"] += 1
                    else:
                        ep_ok[a] = False
            for a in arms:
                if ep_ok[a]:
                    arms[a]["4/4_rev"] += 1
        t1_res[task_name] = {
            "mean_u_para": u_sum / (4 * n_ep),
            "arms": {a: {"acc": v["acc"] / (4 * n_ep), "4/4_rev": v["4/4_rev"] / n_ep} for a, v in arms.items()},
        }
        print(f"\n=== Test 1 ({task_name}, mean u_para={t1_res[task_name]['mean_u_para']:.3f}) ===")
        for a, v in t1_res[task_name]["arms"].items():
            print(f"  {a:14}: acc={v['acc']:6.1%} | 4/4_rev={v['4/4_rev']:6.1%}")

    # Test 2: Pronoun-Mediated Counterfactual Binding in M_t.
    t2_arms = {a: {"acc": 0, "4/4_rev": 0} for a in ("sym", "para", "flat_poe", "entropy_gated")}
    for _ in range(n_ep):
        f_w, m_w = str(rng.choice(fem)), str(rng.choice(mal))
        o1, o2 = [str(x) for x in rng.choice(obj, size=2, replace=False)]
        f_id, m_id, o1_id, o2_id = w2i[f_w], w2i[m_w], w2i[o1], w2i[o2]
        she_id, he_id = w2i["she"], w2i["he"]
        ep_ok = {a: True for a in t2_arms}
        for (f_obj, m_obj) in ((o1_id, o2_id), (o2_id, o1_id)):
            for a in t2_arms:
                mat = np.zeros((64, 64), dtype=np.float64)
                if a == "entropy_gated":
                    _, c_she, _ = gated_coref(m, [0, 2], [f_id, m_id], 4, she_id)
                    _, c_he, _ = gated_coref(m, [0, 2], [f_id, m_id], 8, he_id)
                else:
                    mode = "combined" if a == "flat_poe" else a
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

    # Test 3: Real unseen LittleStories with E_ctx threshold >= 0.60 + entropy-gated PoE.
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
                    a_g, _, u_p = gated_coref(m, cpos, cids, idx, wid, e_vals=e_vals, gamma=3.0)
                    samples.append(
                        {
                            "context": " ".join(toks[max(0, idx - 12) : idx + 3]),
                            "pronoun": w,
                            "resolved": f"{toks[cpos[int(np.argmax(a_g))]]} ({a_g.max():.2f}, u={u_p:.2f})",
                        }
                    )
                    if len(samples) >= 8:
                        break
        if len(samples) >= 8:
            break

    print("\n=== Test 3 (Real Unseen LittleStories: Entropy-Gated + E_ctx) ===")
    for s in samples:
        print(f"  [{s['pronoun']} -> {s['resolved']:24}] ... {s['context']}")

    out = {"test1_coref": t1_res, "test2_binding_Mt": t2_res, "test3_real_samples": samples}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
