"""ex129a: Associative Memory Head Inside the Loop (Multi-Hop Chaining).

Part 1: Controlled 2-hop and 3-hop associative chaining with counterfactual
swaps on live Projected-Delta memory M_t using Whitman's compiled D27 codes
vs. random and PPMI-SVD codes.
Part 2: Live multi-hop associative chaining on Whitman's 38 held-out poems
(17,157 BPE targets).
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


def unit(v):
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def softmax_rows(x):
    z = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def write_pdelta(mat, key, val, beta=1.0):
    """Projected-Delta write: M <- M + beta * (v - (v^T M k) v) k^T."""
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def run_chaining_probe(codes, content_ids, n_episodes=500, n_distractors=6, seed=1291):
    """Test 2-hop and 3-hop transitive chaining + counterfactual both-world reversal."""
    rng = np.random.default_rng(seed)
    dim = codes.shape[1]
    res = {}

    for hops in (2, 3):
        # Need 2 chains of length (hops + 1) plus 2*n_distractors tokens.
        need = 2 * (hops + 1) + 2 * n_distractors
        arms = ("K1_1hop", "K2_loop", "K3_loop", "K3_frozen")
        acc = {a: 0 for a in arms}
        both_rev = {a: 0 for a in arms}
        margin_sum = {a: 0.0 for a in arms}

        for _ in range(n_episodes):
            toks = rng.choice(content_ids, size=need, replace=False)
            chain1 = toks[: hops + 1]
            chain2 = toks[hops + 1 : 2 * (hops + 1)]
            dist = toks[2 * (hops + 1) :]

            # World A: chain1 intact (A1->B1->C1[->D1]), chain2 intact (A2->B2->C2[->D2]).
            # World B (counterfactual swap at hop 1): A1->B2, A2->B1; rest unchanged.
            worlds = [
                (
                    [(chain1[i], chain1[i + 1]) for i in range(hops)]
                    + [(chain2[i], chain2[i + 1]) for i in range(hops)],
                    chain1[-1],
                    chain2[-1],
                ),
                (
                    [(chain1[0], chain2[1])]
                    + [(chain1[i], chain1[i + 1]) for i in range(1, hops)]
                    + [(chain2[0], chain1[1])]
                    + [(chain2[i], chain2[i + 1]) for i in range(1, hops)],
                    chain2[-1],
                    chain1[-1],
                ),
            ]

            world_correct = {a: [] for a in arms}
            for edges, tgt1, alt1 in worlds:
                mat = np.zeros((dim, dim), dtype=np.float64)
                # Write distractors + chain edges in shuffled order.
                all_edges = list(edges) + [
                    (dist[2 * j], dist[2 * j + 1]) for j in range(n_distractors)
                ]
                rng.shuffle(all_edges)
                for u_id, v_id in all_edges:
                    write_pdelta(mat, codes[u_id], codes[v_id], beta=1.0)

                q0 = codes[chain1[0]]
                q1 = unit(mat @ q0)
                q2 = unit(mat @ q1)
                q3 = unit(mat @ q2)
                # Frozen-query control: 3 damped steps always querying with q0.
                qf = q0.copy()
                for _ in range(3):
                    qf = unit(0.5 * qf + 0.5 * (mat @ q0))

                reads = {
                    "K1_1hop": q1,
                    "K2_loop": q2,
                    "K3_loop": q3,
                    "K3_frozen": qf,
                }
                for a, r in reads.items():
                    s_tgt = float(r @ codes[tgt1])
                    s_alt = float(r @ codes[alt1])
                    ok = s_tgt > s_alt
                    world_correct[a].append(ok)
                    if ok:
                        acc[a] += 1
                    margin_sum[a] += s_tgt - s_alt

            for a in arms:
                if all(world_correct[a]):
                    both_rev[a] += 1

        res[f"{hops}hop"] = {
            a: {
                "acc": acc[a] / (2 * n_episodes),
                "both_world_rev": both_rev[a] / n_episodes,
                "mean_margin": margin_sum[a] / (2 * n_episodes),
            }
            for a in arms
        }
    return res


def prelude_logits(model, prefix):
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = model.logp.copy()
    for k, token in enumerate(x[::-1][: len(model.lags)]):
        score += model.lags[k][token] / (k + 1)
    score += model.forward.score(x)
    score += model.deep.memory_score(x)
    return score


def score_from_logits(model, prefix, raw_score):
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = raw_score.copy()
    pre_probs = np.exp(score - score.max())
    pre_probs /= pre_probs.sum()
    score += model.forward.copy_score(x, pre_probs)
    base = np.exp(score - score.max())
    base /= base.sum()
    ptr = model.pointer(x)
    ev = np.zeros(len(score), dtype=np.float64)
    reads = np.array([ptr, *routes(x, 1, len(score)), *routes(x, 2, len(score)), ev])
    routed = combine(base, reads, model.routed)
    return model.invention.apply(prefix, base, routed)


def extract_chain_features(model, codes, content_mask, prefix):
    """Build live self-typed M_t over content tokens in prefix and run 1, 2, 3 associative hops."""
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    known = x[x != 0]
    dim = codes.shape[1]
    z = np.zeros(dim, dtype=np.float64)
    if len(known) < 2:
        return z, z, z, z

    # Write consecutive content-token transitions (prev_c -> cur_c) into M_t.
    ck = known[content_mask[known]][-48:]
    if len(ck) < 2:
        return z, z, z, z

    mat = np.zeros((dim, dim), dtype=np.float64)
    for u_id, v_id in zip(ck[:-1], ck[1:]):
        if u_id != v_id:
            write_pdelta(mat, codes[u_id], codes[v_id], beta=0.75)

    q0 = codes[ck[-1]]
    r1 = mat @ q0
    n1 = float(np.linalg.norm(r1))
    if n1 > 1e-8:
        r2 = mat @ (r1 / n1)
    else:
        r2 = z.copy()
    n2 = float(np.linalg.norm(r2))
    if n2 > 1e-8:
        r3 = mat @ (r2 / n2)
    else:
        r3 = z.copy()

    # Frozen-query control: 3 damped steps always querying with q0.
    rf = r1.copy()
    for _ in range(2):
        rf = 0.5 * rf + 0.5 * (mat @ q0)
    return r1, r2, r3, rf


def collect_whitman_chain_data(model, codes, content_mask, rows, max_samples=None, seed=1292):
    rng = np.random.default_rng(seed)
    indices = list(range(len(rows)))
    if max_samples is not None:
        rng.shuffle(indices)

    r1_l, r2_l, r3_l, rf_l = [], [], [], []
    pre_l, tgt_l, pref_l = [], [], []

    for p_idx in indices:
        row = rows[p_idx]
        if len(row) < 2:
            continue
        step = 1 if max_samples is None else max(1, len(row) // 50)
        for i in range(1, len(row)):
            if row[i] == 0:
                continue
            if max_samples is not None and ((i - 1) % step != 0):
                continue
            prefix = row[max(0, i - WINDOW) : i]
            r1, r2, r3, rf = extract_chain_features(model, codes, content_mask, prefix)
            r1_l.append(r1)
            r2_l.append(r2)
            r3_l.append(r3)
            rf_l.append(rf)
            pre_l.append(prelude_logits(model, prefix).astype("f"))
            tgt_l.append(int(row[i]))
            pref_l.append(prefix)
            if max_samples is not None and len(tgt_l) >= max_samples:
                break
        if max_samples is not None and len(tgt_l) >= max_samples:
            break

    return {
        "r1": np.asarray(r1_l, dtype=np.float64),
        "r2": np.asarray(r2_l, dtype=np.float64),
        "r3": np.asarray(r3_l, dtype=np.float64),
        "rf": np.asarray(rf_l, dtype=np.float64),
        "pre_logits": np.asarray(pre_l, dtype=np.float64),
        "targets": np.asarray(tgt_l, dtype=int),
        "prefixes": pref_l,
    }


def fit_coda(feat, pre_logits, targets, reg_scale=1e-1):
    p0 = softmax_rows(pre_logits)
    r = -p0
    r[np.arange(len(targets)), targets] += 1.0
    d = feat.shape[1]
    reg = reg_scale * len(feat)
    w = np.linalg.solve(feat.T @ feat + reg * np.eye(d), feat.T @ r)
    w[:, 0] = 0.0
    return w


def eval_whitman(model, data, delta_logits=None):
    totals = np.zeros((3, 4), dtype=np.float64)
    counts = np.zeros(3, dtype=int)
    for idx, (prefix, target, pre_l) in enumerate(
        zip(data["prefixes"], data["targets"], data["pre_logits"])
    ):
        raw = pre_l if delta_logits is None else (pre_l + delta_logits[idx])
        p = score_from_logits(model, prefix, raw)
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
    a = totals[0] / counts[0]
    nw = totals[2] / counts[2]
    return {
        "all_bits": float(a[0]),
        "all_top1": float(a[1]),
        "all_top32": float(a[2]),
        "cond_absent_bits": float(nw[3]),
    }


def main():
    t0 = time.time()
    with np.load(WHITMAN_WEIGHTS) as bank:
        model = Model(bank)
        merges = bank["merges"]
        d27_codes = bank["id_codes"].astype(np.float64)
        ppmi_codes = bank["proj_unit"][:, :64].astype(np.float64)
        ppmi_codes /= np.linalg.norm(ppmi_codes, axis=1, keepdims=True).clip(1e-12)
        ppmi_codes[0] = 0.0
        content_mask = bank["proj_idf"].astype(np.float64) >= 0.70
        content_mask[0] = False

    rng = np.random.default_rng(42)
    rand_codes = rng.normal(size=d27_codes.shape)
    rand_codes /= np.linalg.norm(rand_codes, axis=1, keepdims=True).clip(1e-12)
    rand_codes[0] = 0.0

    content_ids = np.where(content_mask)[0]

    # Part 1: Controlled 2-hop and 3-hop associative chaining probe.
    print("=== Part 1: Controlled 2-Hop & 3-Hop Associative Chaining (500 episodes, 6 distractors) ===")
    probe_results = {}
    for label, cmat in (("D27_compiled", d27_codes), ("Random_64D", rand_codes), ("PPMI_SVD_64D", ppmi_codes)):
        pr = run_chaining_probe(cmat, content_ids, n_episodes=500, n_distractors=6)
        probe_results[label] = pr
        print(f"\n[{label}]")
        for hop_key in ("2hop", "3hop"):
            row = pr[hop_key]
            print(
                f"  {hop_key}: "
                + " | ".join(
                    f"{a}: acc={row[a]['acc']:.1%} both={row[a]['both_world_rev']:.1%} m={row[a]['mean_margin']:+.3f}"
                    for a in ("K1_1hop", "K2_loop", "K3_loop", "K3_frozen")
                )
            )

    # Part 2: Natural verse test on Whitman's 38 held-out poems.
    print("\n=== Part 2: Live Multi-Hop Associative Chaining on Whitman (38 held-out poems) ===")
    train_all, test_poems = split(CORPUS)
    const_poems = train_all[len(test_poems) :]
    const_rows = encode(const_poems, model.terms, merges)
    test_rows = encode(test_poems, model.terms, merges)

    tr = collect_whitman_chain_data(model, d27_codes, content_mask, const_rows, max_samples=10000)
    te = collect_whitman_chain_data(model, d27_codes, content_mask, test_rows, max_samples=None)

    whitman_results = {}
    whitman_results["A_prelude"] = eval_whitman(model, te, None)
    print(f"  A_prelude    : bits={whitman_results['A_prelude']['all_bits']:.4f} top1={whitman_results['A_prelude']['all_top1']:.2%}")

    arm_feats = {
        "B_hop1": (tr["r1"], te["r1"]),
        "C_hop2_loop": (np.concatenate([tr["r1"], tr["r2"]], axis=1), np.concatenate([te["r1"], te["r2"]], axis=1)),
        "D_hop3_loop": (
            np.concatenate([tr["r1"], tr["r2"], tr["r3"]], axis=1),
            np.concatenate([te["r1"], te["r2"], te["r3"]], axis=1),
        ),
        "E_hop3_frozen": (
            np.concatenate([tr["r1"], tr["rf"]], axis=1),
            np.concatenate([te["r1"], te["rf"]], axis=1),
        ),
    }

    for name, (f_tr, f_te) in arm_feats.items():
        w = fit_coda(f_tr, tr["pre_logits"], tr["targets"])
        res = eval_whitman(model, te, f_te @ w)
        whitman_results[name] = res
        print(f"  {name:13}: bits={res['all_bits']:.4f} top1={res['all_top1']:.2%} cond_abs={res['cond_absent_bits']:.4f}")

    out = {"part1_chaining_probe": probe_results, "part2_whitman_verse": whitman_results}
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
