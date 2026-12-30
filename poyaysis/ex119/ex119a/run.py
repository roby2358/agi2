"""ex119a: Shared residual-state writes before decoding (resid-write-8vn3)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

EX119_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

_spec = importlib.util.spec_from_file_location("ex119_base", EX119_DIR / "run.py")
_ex119 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex119)

CORPUS_PATH = _ex119.CORPUS_PATH
EPS = _ex119.EPS
GAMMA = _ex119.GAMMA
ROUTED = _ex119.ROUTED
WEIGHTS_PATH = _ex119.WEIGHTS_PATH
WINDOW = _ex119.WINDOW
Model = _ex119.Model
apply_route = _ex119.apply_route
arm3_decode_route = _ex119.arm3_decode_route
base_prefixes = _ex119.base_prefixes
build_condition_pair = _ex119.build_condition_pair
cases = _ex119.cases
combine = _ex119.combine
encode = _ex119.encode
paired_stats = _ex119.paired_stats
pass1_state = _ex119.pass1_state
provenance = _ex119.provenance
softmax = _ex119.softmax
split = _ex119.split
unit_rows = _ex119.unit_rows


def pointer_vector_write(model, x, E):
    """Write Pointer's attention distribution into the 256-dim residual state."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    if not len(x) or not x[-1]:
        return np.zeros(E.shape[1], dtype=np.float64), 0.0
    cue = x[-1]
    score = 0.5 * model.lags[0][cue, x].astype(np.float64)
    score[1:] += 2.0 * (model.unit[x[:-1]] @ model.unit[cue]) * (x[:-1] != 0)
    score[x == 0] = -np.inf
    if not np.any(np.isfinite(score)):
        return np.zeros(E.shape[1], dtype=np.float64), 0.0
    vote = np.exp(score - np.max(score)) / np.sqrt(np.arange(len(x), 0, -1))
    w = vote / vote.sum()
    return w @ E[x], 1.0


def decode_state_prefix(x, E, h, scale=1.0, gamma=GAMMA):
    """Decode a 256-dim residual state vector over unique known prefix IDs."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    route = np.zeros(E.shape[0], dtype=np.float64)
    ids = np.unique(x[x != 0])
    if scale <= EPS or not len(ids):
        return route
    norm = float(np.linalg.norm(h))
    if norm <= EPS:
        route[ids] = scale / len(ids)
        return route
    logits = gamma * (E[ids] @ h)
    route[ids] = scale * softmax(logits)
    return route


def arm_a_shared_routed(model, x, E, r_ev, m_ev):
    """Arm A: Pointer and Event both write into ONE 256-dim state h = (1-m)*r_ptr + r_ev."""
    r_ptr, m_ptr = pointer_vector_write(model, x, E)
    m_eff = 0.0 if m_ev <= EPS else float(m_ev)
    h = (1.0 - m_eff) * r_ptr + r_ev
    scale = max(m_eff, m_ptr)
    # Normalize by scale so temperature gamma stays calibrated
    h_q = h / max(scale, EPS) if scale > EPS else h
    return decode_state_prefix(x, E, h_q, scale=scale), h


def arm_b_residual_logits(model, x, E, r_ev, m_ev, alpha_ev=3.0, alpha_ptr=1.0):
    """Arm B: Write Pointer + Event directly into base logit stream before softmax (no Pointer prob-mix)."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    score = model.logp.copy().astype(np.float64)
    for k, token in enumerate(x[::-1][:4]):
        score += model.lags[k][token] / (k + 1)
    score += model.forward.score(x)

    r_ptr, _ = pointer_vector_write(model, x, E)
    m_eff = 0.0 if m_ev <= EPS else float(m_ev)
    # Unified 256-dim residual logit write over vocabulary E
    h_res = alpha_ptr * (1.0 - m_eff) * r_ptr + alpha_ev * r_ev
    if np.any(h_res != 0.0):
        logits_add = E @ h_res
        logits_add[0] = 0.0
        score += logits_add

    base = np.exp(score - np.max(score))
    base /= base.sum()

    # Keep only the non-Pointer prefix routes (routes 1..4) at their native weights
    _, reads = model.inspect(x)
    reads_mod = reads.copy()
    reads_mod[0] = 0.0
    w = ROUTED.copy()
    w[0] = 0.0
    combined = combine(base, reads_mod, w)
    final = model.invention.apply(x, base, combined)
    return base, combined, final


def arm_c_twopass_reread(model, x, E, r_ev, m_ev):
    """Arm C: Pass 1 writes h1 = (1-m)*r_ptr + r_ev; Pass 2 re-queries prefix with h1 to write h2, then decodes."""
    r_ptr, m_ptr = pointer_vector_write(model, x, E)
    m_eff = 0.0 if m_ev <= EPS else float(m_ev)
    h1 = (1.0 - m_eff) * r_ptr + r_ev
    scale = max(m_eff, m_ptr)
    if scale <= EPS:
        return np.zeros(E.shape[0], dtype=np.float64), h1, np.zeros_like(h1)

    x_win = np.asarray(x[-WINDOW:], dtype=int)
    valid_pos = x_win != 0
    if not valid_pos.any():
        return np.zeros(E.shape[0], dtype=np.float64), h1, np.zeros_like(h1)
    toks = x_win[valid_pos]
    # Pass 2: inspect h1 against prefix tokens to produce refined residual write h2
    q1 = h1 / scale
    a2 = softmax(GAMMA * (E[toks] @ q1))
    h2 = a2 @ E[toks]
    # Residual update: h_out = 0.5 * (q1 + h2)
    h_out = 0.5 * (q1 + h2)
    return decode_state_prefix(x_win, E, h_out, scale=scale), h1, h2


def eval_synthetic(model, E):
    vocab_size = len(model.terms)
    prefixes = list(base_prefixes(vocab_size))
    conditions = ["standard", "bd_swap", "order_reversal", "long_gap", "both_distant"]
    out = {}

    for cond in conditions:
        pairs = [build_condition_pair(raw, cond) for raw in prefixes]
        bs = [b for _, _, b, _ in pairs]
        ds = [d for _, _, _, d in pairs]

        res = {k: ([], []) for k in ("ex119_fb", "arm_a", "arm_b", "arm_c")}
        for x_x, x_y, b, d in pairs:
            for side, arr in ((0, x_x), (1, x_y)):
                base, reads = model.inspect(arr)
                r, m, *_ = pass1_state(arr, E)

                # Reference: ex119 Arm 3 fallback (vocab-space Pointer + Event decode)
                rt_fb = arm3_decode_route(arr, E, r, m, vocab_size)
                _, p_fb = apply_route(model, arr, base, reads, rt_fb, 0.10, fallback_m=m)
                res["ex119_fb"][side].append(p_fb)

                # Arm A: Shared routed state (Pointer + Event in one 256-dim vector)
                rt_a, _ = arm_a_shared_routed(model, arr, E, r, m)
                _, p_a = apply_route(model, arr, base, reads, rt_a, 0.10)
                res["arm_a"][side].append(p_a)

                # Arm B: Residual-stream logit write (no Pointer prob-mix)
                _, _, p_b = arm_b_residual_logits(model, arr, E, r, m)
                res["arm_b"][side].append(p_b)

                # Arm C: Two-pass state-conditioned re-read
                rt_c, _, _ = arm_c_twopass_reread(model, arr, E, r, m)
                _, p_c = apply_route(model, arr, base, reads, rt_c, 0.10)
                res["arm_c"][side].append(p_c)

        out[cond] = {k: paired_stats(px, py, bs, ds) for k, (px, py) in res.items()}
    return out


def eval_heldout(model, E):
    vocab_size = len(model.terms)
    _, held = split(CORPUS_PATH)
    rows = encode(held, model.terms)
    eval_cases = list(cases(rows))
    n = len(eval_cases)

    variants = ["arm0", "ex119_fb", "arm_a", "arm_b", "arm_c"]
    losses = {v: np.zeros(n, dtype=np.float64) for v in variants}
    top32 = {v: np.zeros(n, dtype=bool) for v in variants}
    m_vals = np.zeros(n, dtype=np.float64)
    repeated_mask = np.zeros(n, dtype=bool)

    for idx, (prefix, target) in enumerate(eval_cases):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        repeated_mask[idx] = bool(np.any(x == target))
        base, reads = model.inspect(x)
        r, m, *_ = pass1_state(x, E)
        m_vals[idx] = m

        p0 = model.invention.apply(x, base, combine(base, reads, ROUTED))
        rt_fb = arm3_decode_route(x, E, r, m, vocab_size)
        _, p_fb = apply_route(model, x, base, reads, rt_fb, 0.10, fallback_m=m)
        rt_a, _ = arm_a_shared_routed(model, x, E, r, m)
        _, p_a = apply_route(model, x, base, reads, rt_a, 0.10)
        _, _, p_b = arm_b_residual_logits(model, x, E, r, m)
        rt_c, _, _ = arm_c_twopass_reread(model, x, E, r, m)
        _, p_c = apply_route(model, x, base, reads, rt_c, 0.10)

        for name, p in (
            ("arm0", p0),
            ("ex119_fb", p_fb),
            ("arm_a", p_a),
            ("arm_b", p_b),
            ("arm_c", p_c),
        ):
            losses[name][idx] = -np.log2(p[target])
            top32[name][idx] = (p > p[target]).sum() < 32

    base_loss = losses["arm0"]
    active = m_vals > 0.5
    out = {
        "n_poems": len(held),
        "n_targets": n,
        "active_count": int(active.sum()),
        "activation_rate": float(active.mean()),
        "variants": {},
    }
    for v in variants:
        lv = losses[v]
        out["variants"][v] = {
            "overall_bits": float(lv.mean()),
            "delta_bits": float((lv - base_loss).mean()),
            "repeated_bits": float(lv[repeated_mask].mean()),
            "new_bits": float(lv[~repeated_mask].mean()),
            "top32": float(top32[v].mean()),
            "active_bits": float(lv[active].mean()),
            "active_delta_bits": float((lv[active] - base_loss[active]).mean()),
            "inactive_bits": float(lv[~active].mean()),
            "inactive_delta_bits": float((lv[~active] - base_loss[~active]).mean()),
        }
    return out


def main():
    with np.load(WEIGHTS_PATH) as bank:
        model = Model(bank)
        E = unit_rows(bank["embedding"])
        prov = provenance(bank)

    results = {
        "provenance": prov,
        "synthetic": eval_synthetic(model, E),
        "heldout": eval_heldout(model, E),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    print("=== Synthetic Standard (256 pairs) ===")
    for k, v in results["synthetic"]["standard"].items():
        print(
            f"{k:10} fol={v['follows']:3d} opp={v['opposes']:3d} "
            f"ties={v['ties']:2d} margin={v['mean_margin']:+.5f}"
        )
    print("\n=== Held-out (38 poems, 7627 targets) ===")
    for k, v in results["heldout"]["variants"].items():
        print(
            f"{k:10} bits={v['overall_bits']:.4f} ({v['delta_bits']:+.4f}) "
            f"rep={v['repeated_bits']:.4f} top32={v['top32']:.2%} "
            f"act_d={v['active_delta_bits']:+.4f} inact_d={v['inactive_delta_bits']:+.4f}"
        )


if __name__ == "__main__":
    main()
