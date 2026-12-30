"""ex119: Occurrence-preserving reads writing into a two-pass state (event-pass-eb49)."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

WHITMAN_DIR = Path("/work/whitman")
CORPUS_PATH = Path("/work/agi2/samples/whitman.txt")
OUT_DIR = Path(__file__).resolve().parent

if str(WHITMAN_DIR) not in sys.path:
    sys.path.insert(0, str(WHITMAN_DIR))

from compiler import MODEL as WEIGHTS_PATH, encode, split  # noqa: E402
from model import ROUTED, WINDOW, Model, cases, combine  # noqa: E402

BETA = 20.0
S0 = 32.0
GAMMA = 20.0
EPS = 1e-12
SEED = 97
N_PREFIXES = 256
PREFIX_LEN = 128


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def unit_rows(mat):
    out = np.asarray(mat, dtype=np.float64).copy()
    norms = np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)
    out /= norms
    out[0] = 0.0
    return out


def pass1_state(x, E, beta=BETA, s0=S0):
    """Address completed known triples and write (r, m)."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    dim = E.shape[1]
    empty_f = np.zeros(0, dtype=np.float64)
    empty_i = np.zeros(0, dtype=int)
    if len(x) < 3 or x[-1] == 0 or x[-2] == 0:
        return np.zeros(dim, dtype=np.float64), 0.0, empty_f, empty_i, empty_f

    left, center, succ = x[:-2], x[1:-1], x[2:]
    valid = (left != 0) & (center != 0) & (succ != 0)
    if not valid.any():
        return np.zeros(dim, dtype=np.float64), 0.0, empty_f, empty_i, empty_f

    left, center, succ = left[valid], center[valid], succ[valid]
    c = (E[left] @ E[x[-2]]) + (E[center] @ E[x[-1]])
    logits = np.empty(len(c) + 1, dtype=np.float64)
    logits[0] = s0
    logits[1:] = beta * c
    w_all = softmax(logits)
    w = w_all[1:]
    m = float(w.sum())
    r = w @ E[succ]
    return r, m, w, succ, c


def arm1_exact_route(x, vocab_size):
    """Exact two-word lookup, uniform over matching completed occurrences."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    route = np.zeros(vocab_size, dtype=np.float64)
    if len(x) < 3 or x[-1] == 0 or x[-2] == 0:
        return route, 0.0
    left, center, succ = x[:-2], x[1:-1], x[2:]
    match = (left == x[-2]) & (center == x[-1]) & (succ != 0)
    if not match.any():
        return route, 0.0
    matched_succ = succ[match]
    route = np.bincount(matched_succ, minlength=vocab_size).astype(np.float64)
    route /= route.sum()
    return route, 1.0


def arm2_direct_route(w, succ, vocab_size):
    """Scatter Pass 1 occurrence weights directly to successor IDs."""
    if not len(w):
        return np.zeros(vocab_size, dtype=np.float64)
    return np.bincount(succ, weights=w, minlength=vocab_size).astype(np.float64)


def arm3_decode_route(x, E, r, m, vocab_size, gamma=GAMMA, eps=EPS):
    """Pass 2: decode (r, m) by querying unique known prefix word IDs."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    route = np.zeros(vocab_size, dtype=np.float64)
    ids = np.unique(x[x != 0])
    if m <= eps or not len(ids):
        return route
    query = r / m
    logits = gamma * (E[ids] @ query)
    route[ids] = m * softmax(logits)
    return route


def apply_route(model, x, base, reads, route, allocation, fallback_m=None):
    """Mix replacement route into Whitman's native combine() and Invention.apply()."""
    r_mod = reads.copy()
    w = ROUTED.copy()
    if fallback_m is not None:
        m_eff = 0.0 if fallback_m <= EPS else float(fallback_m)
        r_mod[0] = (1.0 - m_eff) * reads[0] + route
        w[0] = 0.10
    elif abs(allocation - 0.10) < 1e-9:
        r_mod[0] = route
        w[0] = 0.10
    elif abs(allocation - 0.16) < 1e-9:
        r_mod[0] = route
        r_mod[1] = 0.0
        w[0] = 0.16
        w[1] = 0.0
    else:
        raise ValueError(f"Unsupported allocation: {allocation}")
    combined = combine(base, r_mod, w)
    final = model.invention.apply(x, base, combined)
    return combined, final


def base_prefixes(vocab_size, n=N_PREFIXES, length=PREFIX_LEN, seed=SEED):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield rng.choice(np.arange(1, vocab_size), length, replace=False)


def swap_triple(arr, idx_a, idx_b):
    """Swap 3-token slices [idx_a-1:idx_a+2] and [idx_b-1:idx_b+2] in-place."""
    tmp = arr[idx_a - 1 : idx_a + 2].copy()
    arr[idx_a - 1 : idx_a + 2] = arr[idx_b - 1 : idx_b + 2]
    arr[idx_b - 1 : idx_b + 2] = tmp


def build_condition_pair(raw, condition):
    """Build (x_X, x_Y, b_target, d_target) for a given synthetic condition."""
    x = raw.copy()
    if condition == "no_a":
        # No earlier occurrence of A = x[-1]; keep b, d at -16, -48.
        b, d = int(x[-16]), int(x[-48])
        x_x = x.copy()
        x_y = x.copy()
        x_x[-2] = x[-18]
        x_y[-2] = x[-50]
        assert not np.any(x_x[:-1] == x_x[-1])
        assert not np.any(x_y[:-1] == x_y[-1])
        return x_x, x_y, b, d

    if condition == "a_only_distractors":
        # Earlier Z A D (-48) and W A B (-16), but query cues X, Y are unrelated.
        x[-17] = x[-49] = x[-1]
        b, d = int(x[-16]), int(x[-48])
        x_x = x.copy()
        x_y = x.copy()
        x_x[-2] = x[-30]
        x_y[-2] = x[-70]
        for arr in (x_x, x_y):
            assert not np.any((arr[:-2] == arr[-2]) & (arr[1:-1] == arr[-1]))
        return x_x, x_y, b, d

    # Standard base: Y A D at (-50, -49, -48), X A B at (-18, -17, -16)
    x[-17] = x[-49] = x[-1]
    if condition == "standard":
        b, d = int(x[-16]), int(x[-48])
        x_x, x_y = x.copy(), x.copy()
        x_x[-2], x_y[-2] = x[-18], x[-50]
    elif condition == "bd_swap":
        x[-16], x[-48] = x[-48], x[-16]
        b, d = int(x[-16]), int(x[-48])
        x_x, x_y = x.copy(), x.copy()
        x_x[-2], x_y[-2] = x[-18], x[-50]
    elif condition == "order_reversal":
        swap_triple(x, -17, -49)
        # Now X A B is at (-50, -49, -48) and Y A D is at (-18, -17, -16)
        b, d = int(x[-48]), int(x[-16])
        x_x, x_y = x.copy(), x.copy()
        x_x[-2], x_y[-2] = x[-50], x[-18]
    elif condition == "long_gap":
        swap_triple(x, -49, -97)
        # Y A D at (-98, -97, -96), X A B at (-18, -17, -16)
        b, d = int(x[-16]), int(x[-96])
        x_x, x_y = x.copy(), x.copy()
        x_x[-2], x_y[-2] = x[-18], x[-98]
    elif condition == "both_distant":
        swap_triple(x, -49, -97)
        swap_triple(x, -17, -49)
        # Y A D at (-98, -97, -96), X A B at (-50, -49, -48)
        b, d = int(x[-48]), int(x[-96])
        x_x, x_y = x.copy(), x.copy()
        x_x[-2], x_y[-2] = x[-50], x[-98]
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return x_x, x_y, b, d


def paired_stats(px_list, py_list, bs, ds):
    """Compute strict paired follows, opposes, ties, signed margin, and binary B-wins."""
    follows = opposes = ties = 0
    margins = []
    b_wins_x = b_wins_y = 0
    bin_follows = bin_opposes = 0
    for px, py, b, d in zip(px_list, py_list, bs, ds):
        dx = float(px[b] - px[d])
        dy = float(py[d] - py[b])
        margins.append(0.5 * (dx + dy))
        if dx == 0.0 or dy == 0.0:
            ties += 1
        elif dx > 0.0 and dy > 0.0:
            follows += 1
        elif dx < 0.0 and dy < 0.0:
            opposes += 1
        bx = int(px[b] > px[d])
        by = int(py[b] > py[d])
        b_wins_x += bx
        b_wins_y += by
        if bx - by > 0:
            bin_follows += 1
        elif bx - by < 0:
            bin_opposes += 1
    return {
        "follows": follows,
        "opposes": opposes,
        "ties": ties,
        "mean_margin": float(np.mean(margins)),
        "b_wins_x": b_wins_x,
        "b_wins_y": b_wins_y,
        "binary_follows": bin_follows,
        "binary_opposes": bin_opposes,
    }


def eval_synthetic(model, E, E64):
    vocab_size = len(model.terms)
    prefixes = list(base_prefixes(vocab_size))
    matched_conditions = [
        "standard",
        "bd_swap",
        "order_reversal",
        "long_gap",
        "both_distant",
    ]
    missing_conditions = ["no_a", "a_only_distractors"]

    matched_results = {}
    interventions = {}
    ablation_64 = {}

    for cond in matched_conditions:
        pairs = [build_condition_pair(raw, cond) for raw in prefixes]
        bs = [b for _, _, b, _ in pairs]
        ds = [d for _, _, _, d in pairs]

        # Precompute native inspect + Pass 1 states for both endings
        cache_x = []
        cache_y = []
        for x_x, x_y, b, d in pairs:
            bx_base, bx_reads = model.inspect(x_x)
            by_base, by_reads = model.inspect(x_y)
            rx, mx, wx, sx, cx = pass1_state(x_x, E)
            ry, my, wy, sy, cy = pass1_state(x_y, E)
            cache_x.append((x_x, bx_base, bx_reads, rx, mx, wx, sx, cx))
            cache_y.append((x_y, by_base, by_reads, ry, my, wy, sy, cy))

        cond_out = {}

        # Arm 0: Native Whitman
        arm0_px = [model.invention.apply(x, b0, combine(b0, r0, ROUTED)) for x, b0, r0, *_ in cache_x]
        arm0_py = [model.invention.apply(x, b0, combine(b0, r0, ROUTED)) for x, b0, r0, *_ in cache_y]
        arm0_rx = [r0[0] for _, _, r0, *_ in cache_x]
        arm0_ry = [r0[0] for _, _, r0, *_ in cache_y]
        cond_out["arm0"] = {
            "mean_m": None,
            "retrieval_acc": None,
            "route": paired_stats(arm0_rx, arm0_ry, bs, ds),
            "final": paired_stats(arm0_px, arm0_py, bs, ds),
        }

        # Arms 1, 2, 3 across allocations 0.10 and 0.16
        for arm in (1, 2, 3):
            routes_x, routes_y, ms = [], [], []
            ret_hits = 0
            for (x_x, _, _, rx, mx, wx, sx, _), (x_y, _, _, ry, my, wy, sy, _), b, d in zip(
                cache_x, cache_y, bs, ds
            ):
                if arm == 1:
                    rtx, m1x = arm1_exact_route(x_x, vocab_size)
                    rty, m1y = arm1_exact_route(x_y, vocab_size)
                    ms.extend([m1x, m1y])
                    if rtx[b] > rtx[d]:
                        ret_hits += 1
                    if rty[d] > rty[b]:
                        ret_hits += 1
                elif arm == 2:
                    rtx = arm2_direct_route(wx, sx, vocab_size)
                    rty = arm2_direct_route(wy, sy, vocab_size)
                    ms.extend([mx, my])
                    if len(wx) and sx[int(np.argmax(wx))] == b:
                        ret_hits += 1
                    if len(wy) and sy[int(np.argmax(wy))] == d:
                        ret_hits += 1
                else:
                    rtx = arm3_decode_route(x_x, E, rx, mx, vocab_size)
                    rty = arm3_decode_route(x_y, E, ry, my, vocab_size)
                    ms.extend([mx, my])
                    if len(wx) and sx[int(np.argmax(wx))] == b:
                        ret_hits += 1
                    if len(wy) and sy[int(np.argmax(wy))] == d:
                        ret_hits += 1
                routes_x.append(rtx)
                routes_y.append(rty)

            r_stats = paired_stats(routes_x, routes_y, bs, ds)
            for alloc in (0.10, 0.16):
                key = f"arm{arm}_{int(round(alloc * 100)):02d}"
                fx, fy = [], []
                for (x_x, b0, r0, *_), (x_y, b1, r1, *_), rtx, rty in zip(
                    cache_x, cache_y, routes_x, routes_y
                ):
                    _, p_fx = apply_route(model, x_x, b0, r0, rtx, alloc)
                    _, p_fy = apply_route(model, x_y, b1, r1, rty, alloc)
                    fx.append(p_fx)
                    fy.append(p_fy)
                cond_out[key] = {
                    "mean_m": float(np.mean(ms)),
                    "retrieval_acc": ret_hits / (2.0 * len(pairs)),
                    "route": r_stats,
                    "final": paired_stats(fx, fy, bs, ds),
                }

        matched_results[cond] = cond_out

        # Causal interventions on Arm 3 at 0.10
        int_out = {}
        for mode in ("intact", "zero", "swap"):
            rx_l, ry_l, cx_l, cy_l, fx_l, fy_l = [], [], [], [], [], []
            donor_ms, recip_ms = [], []
            for (x_x, b0, r0, rx, mx, *_), (x_y, b1, r1, ry, my, *_) in zip(cache_x, cache_y):
                if mode == "intact":
                    r_use_x, r_use_y = rx, ry
                elif mode == "zero":
                    r_use_x = np.zeros_like(rx)
                    r_use_y = np.zeros_like(ry)
                else:
                    r_use_x, r_use_y = ry, rx
                donor_ms.extend([my if mode == "swap" else mx, mx if mode == "swap" else my])
                recip_ms.extend([mx, my])
                rtx = arm3_decode_route(x_x, E, r_use_x, mx, vocab_size)
                rty = arm3_decode_route(x_y, E, r_use_y, my, vocab_size)
                comb_x, fin_x = apply_route(model, x_x, b0, r0, rtx, 0.10)
                comb_y, fin_y = apply_route(model, x_y, b1, r1, rty, 0.10)
                rx_l.append(rtx)
                ry_l.append(rty)
                cx_l.append(comb_x)
                cy_l.append(comb_y)
                fx_l.append(fin_x)
                fy_l.append(fin_y)
            int_out[mode] = {
                "mean_donor_m": float(np.mean(donor_ms)),
                "mean_recipient_m": float(np.mean(recip_ms)),
                "route": paired_stats(rx_l, ry_l, bs, ds),
                "combined": paired_stats(cx_l, cy_l, bs, ds),
                "final": paired_stats(fx_l, fy_l, bs, ds),
            }
        interventions[cond] = int_out

        # 64-dim ablation on standard condition only
        if cond == "standard":
            for label, mat in (("dim256", E), ("dim64", E64)):
                rtx_l, rty_l, fx_l, fy_l = [], [], [], []
                ret_hits = 0
                max_dist_cos, margins_cos, target_mass = [], [], []
                for (x_x, b0, r0, *_), (x_y, b1, r1, *_), b, d in zip(
                    cache_x, cache_y, bs, ds
                ):
                    for arr, b_base, b_reads, tgt, r_list, f_list in (
                        (x_x, b0, r0, b, rtx_l, fx_l),
                        (x_y, b1, r1, d, rty_l, fy_l),
                    ):
                        r, m, w, succ, c = pass1_state(arr, mat)
                        if len(w) and succ[int(np.argmax(w))] == tgt:
                            ret_hits += 1
                        tgt_mask = succ == tgt
                        if tgt_mask.any() and (~tgt_mask).any():
                            t_cos = float(c[tgt_mask].max())
                            d_cos = float(c[~tgt_mask].max())
                            max_dist_cos.append(d_cos)
                            margins_cos.append(t_cos - d_cos)
                        rt = arm3_decode_route(arr, mat, r, m, vocab_size)
                        target_mass.append(float(rt[tgt]))
                        _, fin = apply_route(model, arr, b_base, b_reads, rt, 0.10)
                        r_list.append(rt)
                        f_list.append(fin)
                ablation_64[label] = {
                    "retrieval_acc": ret_hits / (2.0 * len(pairs)),
                    "mean_max_distractor_cos": float(np.mean(max_dist_cos)),
                    "mean_retrieval_cos_margin": float(np.mean(margins_cos)),
                    "mean_decoded_target_mass": float(np.mean(target_mass)),
                    "route": paired_stats(rtx_l, rty_l, bs, ds),
                    "final_10": paired_stats(fx_l, fy_l, bs, ds),
                }

    # Missing-cue controls
    missing_results = {}
    for cond in missing_conditions:
        pairs = [build_condition_pair(raw, cond) for raw in prefixes]
        cond_out = {}
        # Precompute abstaining baselines for TV distance
        abstain_cache = {}
        for alloc in (0.10, 0.16):
            ab_list = []
            for x_x, x_y, b, d in pairs:
                for arr in (x_x, x_y):
                    base0, reads0 = model.inspect(arr)
                    _, p_ab = apply_route(
                        model, arr, base0, reads0, np.zeros(vocab_size), alloc
                    )
                    ab_list.append((arr, base0, reads0, p_ab, b, d))
            abstain_cache[alloc] = ab_list

        for arm in (1, 2, 3):
            for alloc in (0.10, 0.16):
                key = f"arm{arm}_{int(round(alloc * 100)):02d}"
                ms, dist_mass, tvs = [], [], []
                for arr, base0, reads0, p_ab, b, d in abstain_cache[alloc]:
                    if arm == 1:
                        rt, m = arm1_exact_route(arr, vocab_size)
                    else:
                        r, m, w, succ, _ = pass1_state(arr, E)
                        rt = (
                            arm2_direct_route(w, succ, vocab_size)
                            if arm == 2
                            else arm3_decode_route(arr, E, r, m, vocab_size)
                        )
                    _, p_fin = apply_route(model, arr, base0, reads0, rt, alloc)
                    ms.append(m)
                    dist_mass.append(float(rt[b] + rt[d]))
                    tvs.append(0.5 * float(np.abs(p_fin - p_ab).sum()))
                ms_arr = np.asarray(ms, dtype=np.float64)
                cond_out[key] = {
                    "mean_m": float(ms_arr.mean()),
                    "p95_m": float(np.percentile(ms_arr, 95)),
                    "false_activation_rate": float((ms_arr > 0.5).mean()),
                    "mean_distractor_mass": float(np.mean(dist_mass)),
                    "mean_tv_disturbance": float(np.mean(tvs)),
                }
        missing_results[cond] = cond_out

    return {
        "matched": matched_results,
        "missing_cue": missing_results,
        "interventions_arm3_10": interventions,
        "ablation_64_standard": ablation_64,
    }


def eval_heldout(model, E):
    vocab_size = len(model.terms)
    _, held = split(CORPUS_PATH)
    rows = encode(held, model.terms)
    eval_cases = list(cases(rows))
    n_targets = len(eval_cases)

    variants = [
        "arm0",
        "arm1_10",
        "arm1_16",
        "arm2_10",
        "arm2_16",
        "arm3_10",
        "arm3_16",
        "arm3_10_fallback",
    ]
    losses = {v: np.zeros(n_targets, dtype=np.float64) for v in variants}
    top32 = {v: np.zeros(n_targets, dtype=bool) for v in variants}
    m_vals = {
        "arm1": np.zeros(n_targets, dtype=np.float64),
        "arm23": np.zeros(n_targets, dtype=np.float64),
    }
    repeated_mask = np.zeros(n_targets, dtype=bool)

    for idx, (prefix, target) in enumerate(eval_cases):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        repeated_mask[idx] = bool(np.any(x == target))
        base, reads = model.inspect(x)

        # Arm 0
        p0 = model.invention.apply(x, base, combine(base, reads, ROUTED))
        losses["arm0"][idx] = -np.log2(p0[target])
        top32["arm0"][idx] = (p0 > p0[target]).sum() < 32

        # Arm 1
        rt1, m1 = arm1_exact_route(x, vocab_size)
        m_vals["arm1"][idx] = m1
        for alloc, name in ((0.10, "arm1_10"), (0.16, "arm1_16")):
            _, p = apply_route(model, x, base, reads, rt1, alloc)
            losses[name][idx] = -np.log2(p[target])
            top32[name][idx] = (p > p[target]).sum() < 32

        # Pass 1 shared by Arms 2 and 3
        r, m23, w, succ, _ = pass1_state(x, E)
        m_vals["arm23"][idx] = m23
        rt2 = arm2_direct_route(w, succ, vocab_size)
        rt3 = arm3_decode_route(x, E, r, m23, vocab_size)

        for alloc, name in ((0.10, "arm2_10"), (0.16, "arm2_16")):
            _, p = apply_route(model, x, base, reads, rt2, alloc)
            losses[name][idx] = -np.log2(p[target])
            top32[name][idx] = (p > p[target]).sum() < 32

        for alloc, name in ((0.10, "arm3_10"), (0.16, "arm3_16")):
            _, p = apply_route(model, x, base, reads, rt3, alloc)
            losses[name][idx] = -np.log2(p[target])
            top32[name][idx] = (p > p[target]).sum() < 32

        _, p_fb = apply_route(model, x, base, reads, rt3, 0.10, fallback_m=m23)
        losses["arm3_10_fallback"][idx] = -np.log2(p_fb[target])
        top32["arm3_10_fallback"][idx] = (p_fb > p_fb[target]).sum() < 32

    base_loss = losses["arm0"]
    out = {
        "n_poems": len(held),
        "n_targets": n_targets,
        "n_repeated": int(repeated_mask.sum()),
        "n_new": int((~repeated_mask).sum()),
        "variants": {},
    }

    for v in variants:
        lv = losses[v]
        entry = {
            "overall_bits": float(lv.mean()),
            "delta_bits": float((lv - base_loss).mean()),
            "repeated_bits": float(lv[repeated_mask].mean()),
            "new_bits": float(lv[~repeated_mask].mean()),
            "top32": float(top32[v].mean()),
        }
        if v != "arm0":
            mv = m_vals["arm1"] if v.startswith("arm1") else m_vals["arm23"]
            active = mv > 0.5
            entry["mean_m"] = float(mv.mean())
            entry["activation_rate"] = float(active.mean())
            entry["active_count"] = int(active.sum())
            entry["active_bits"] = float(lv[active].mean()) if active.any() else None
            entry["active_delta_bits"] = (
                float((lv[active] - base_loss[active]).mean()) if active.any() else None
            )
            entry["inactive_count"] = int((~active).sum())
            entry["inactive_bits"] = (
                float(lv[~active].mean()) if (~active).any() else None
            )
            entry["inactive_delta_bits"] = (
                float((lv[~active] - base_loss[~active]).mean())
                if (~active).any()
                else None
            )
        out["variants"][v] = entry

    return out


def provenance(bank):
    git_head = subprocess.check_output(
        ["git", "-C", str(WHITMAN_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    git_dirty = bool(
        subprocess.check_output(
            ["git", "-C", str(WHITMAN_DIR), "status", "--porcelain"], text=True
        ).strip()
    )
    file_sha = hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest()
    return {
        "whitman_git_head": git_head,
        "whitman_git_dirty": git_dirty,
        "weights_embedded_digest": str(bank["digest"]),
        "weights_file_sha256": file_sha,
        "numpy_version": np.__version__,
        "seed": SEED,
        "constants": {
            "WINDOW": WINDOW,
            "BETA": BETA,
            "S0": S0,
            "GAMMA": GAMMA,
            "EPS": EPS,
            "N_PREFIXES": N_PREFIXES,
            "PREFIX_LEN": PREFIX_LEN,
        },
    }


def main():
    with np.load(WEIGHTS_PATH) as bank:
        model = Model(bank)
        E = unit_rows(bank["embedding"])
        E64 = unit_rows(model.unit)
        prov = provenance(bank)

    results = {
        "provenance": prov,
        "synthetic": eval_synthetic(model, E, E64),
        "heldout": eval_heldout(model, E),
    }

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    # Compact console summary
    print("=== Provenance ===")
    print("Whitman HEAD:", prov["whitman_git_head"], "dirty:", prov["whitman_git_dirty"])
    print("\n=== Synthetic Standard (256 pairs) ===")
    std = results["synthetic"]["matched"]["standard"]
    for k, v in std.items():
        print(
            f"{k:10} m={str(round(v['mean_m'], 4)) if v['mean_m'] is not None else 'N/A':>6} "
            f"ret={str(round(v['retrieval_acc'], 4)) if v['retrieval_acc'] is not None else 'N/A':>6} "
            f"rt_fol={v['route']['follows']:3d} fin_fol={v['final']['follows']:3d} "
            f"fin_opp={v['final']['opposes']:3d} margin={v['final']['mean_margin']:+.5f}"
        )
    print("\n=== Held-out (38 poems) ===")
    ho = results["heldout"]
    print(f"Targets: {ho['n_targets']} (repeated={ho['n_repeated']}, new={ho['n_new']})")
    for k, v in ho["variants"].items():
        act = f"{v['activation_rate']:.2%}" if "activation_rate" in v else "   N/A"
        ad = f"{v['active_delta_bits']:+.4f}" if v.get("active_delta_bits") is not None else "    N/A"
        print(
            f"{k:17} bits={v['overall_bits']:.4f} ({v['delta_bits']:+.4f}) "
            f"rep={v['repeated_bits']:.4f} top32={v['top32']:.2%} act={act} act_d={ad}"
        )


if __name__ == "__main__":
    main()
