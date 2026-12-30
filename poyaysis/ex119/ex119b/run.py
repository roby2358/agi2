"""ex119b: Evidence-based participation gating for event reads (part-gate-rqiv)."""

import importlib.util
import json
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


def gate_confidence(r, m, power=0):
    """Compute participation gate g = m * ||r/m||^power in [0, 1]."""
    if m <= EPS:
        return 0.0, 0.0
    a = float(np.linalg.norm(r / m))
    a = min(1.0, max(0.0, a))
    g = float(m) * (a ** power)
    return g, a


def apply_gated_event(model, x, base, reads, E, r, m, alpha_max, power=0):
    """Apply evidence-gated event share alpha_max * g, with (1 - m) Pointer fallback."""
    x_win = np.asarray(x[-WINDOW:], dtype=int)
    vocab_size = len(base)
    m_eff = 0.0 if m <= EPS else float(m)
    g, a = gate_confidence(r, m_eff, power=power)

    # Conditional event distribution (sums to 1 when m_eff > 0, else 0)
    ev_dist = np.zeros(vocab_size, dtype=np.float64)
    ids = np.unique(x_win[x_win != 0])
    if m_eff > EPS and len(ids):
        query = r / m_eff
        ev_dist[ids] = softmax(GAMMA * (E[ids] @ query))

    # Build 6-route mix: [Pointer*(1-m), lag1_dir, lag1_2, lag2_dir, lag2_2, Event*g]
    # Keep total routed mass <= 1 by capping alpha_ev at 1 - sum(other active weights).
    w_ptr = 0.10 * (1.0 - m_eff)
    other_w = ROUTED[1:].copy()  # [0.06, 0.01, 0.01, 0.01] -> max 0.09
    w_ev = min(alpha_max * g, 1.0 - w_ptr - float(other_w.sum()))

    vote = (
        w_ptr * reads[0]
        + other_w[0] * reads[1]
        + other_w[1] * reads[2]
        + other_w[2] * reads[3]
        + other_w[3] * reads[4]
        + w_ev * ev_dist
    )
    combined = (1.0 - float(vote.sum())) * base + vote
    final = model.invention.apply(x_win, base, combined)
    return combined, final, w_ev, a


def eval_synthetic(model, E, configs):
    vocab_size = len(model.terms)
    prefixes = list(base_prefixes(vocab_size))

    # 1. Single-match probe (from INKY_MATH.md: earlier X A B at -16, query ends in X A)
    single_out = {}
    # 2. Paired-cue standard probe
    paired_out = {}
    # 3. Conflicting-match probe: X A D (-48) and X A B (-16), query ends in X A
    conflict_out = {}
    # 4. Missing-cue controls (no_a, a_only_distractors)
    missing_out = {"no_a": {}, "a_only_distractors": {}}

    # Precompute native inspect & Pass 1 states
    single_cases = []
    for raw in prefixes:
        x = raw.copy()
        b = int(x[-16])
        x[-17] = x[-1]
        x[-2] = x[-18]
        base, reads = model.inspect(x)
        r, m, *_ = pass1_state(x, E)
        single_cases.append((x, b, base, reads, r, m))

    paired_cases = []
    for raw in prefixes:
        x_x, x_y, b, d = build_condition_pair(raw, "standard")
        bx, rx_reads = model.inspect(x_x)
        by, ry_reads = model.inspect(x_y)
        rx, mx, *_ = pass1_state(x_x, E)
        ry, my, *_ = pass1_state(x_y, E)
        paired_cases.append((x_x, x_y, b, d, bx, rx_reads, rx, mx, by, ry_reads, ry, my))

    conflict_cases = []
    for raw in prefixes:
        x = raw.copy()
        x[-17] = x[-49] = x[-1]
        x[-50] = x[-18]  # same cue X before both As!
        x[-2] = x[-18]
        b, d = int(x[-16]), int(x[-48])
        base, reads = model.inspect(x)
        r, m, *_ = pass1_state(x, E)
        conflict_cases.append((x, b, d, base, reads, r, m))

    missing_cases = {}
    for cond in ("no_a", "a_only_distractors"):
        lst = []
        for raw in prefixes:
            x_x, x_y, b, d = build_condition_pair(raw, cond)
            for arr in (x_x, x_y):
                base, reads = model.inspect(arr)
                p_native = model.invention.apply(arr, base, combine(base, reads, ROUTED))
                r, m, *_ = pass1_state(arr, E)
                lst.append((arr, b, d, base, reads, p_native, r, m))
        missing_cases[cond] = lst

    # Baseline arm0
    s_top1 = []
    s_pb = []
    for x, b, base, reads, _, _ in single_cases:
        p = model.invention.apply(x, base, combine(base, reads, ROUTED))
        s_top1.append(int(p.argmax() == b))
        s_pb.append(float(p[b]))
    single_out["arm0"] = {"top1_rate": float(np.mean(s_top1)), "mean_pb": float(np.mean(s_pb))}

    for name, alpha_max, power in configs:
        # Single-match
        top1, pb, wevs = [], [], []
        for x, b, base, reads, r, m in single_cases:
            _, p, wev, _ = apply_gated_event(model, x, base, reads, E, r, m, alpha_max, power)
            top1.append(int(p.argmax() == b))
            pb.append(float(p[b]))
            wevs.append(wev)
        single_out[name] = {
            "top1_rate": float(np.mean(top1)),
            "mean_pb": float(np.mean(pb)),
            "mean_w_ev": float(np.mean(wevs)),
        }

        # Paired-cue
        px_l, py_l, bs, ds = [], [], [], []
        for x_x, x_y, b, d, bx, rx_r, rx, mx, by, ry_r, ry, my in paired_cases:
            _, px, _, _ = apply_gated_event(model, x_x, bx, rx_r, E, rx, mx, alpha_max, power)
            _, py, _, _ = apply_gated_event(model, x_y, by, ry_r, E, ry, my, alpha_max, power)
            px_l.append(px)
            py_l.append(py)
            bs.append(b)
            ds.append(d)
        paired_out[name] = paired_stats(px_l, py_l, bs, ds)

        # Conflicting-match (measure agreement a, effective share w_ev, and max(p[b], p[d]))
        a_vals, w_vals, sum_bd = [], [], []
        for x, b, d, base, reads, r, m in conflict_cases:
            _, p, wev, a = apply_gated_event(model, x, base, reads, E, r, m, alpha_max, power)
            a_vals.append(a)
            w_vals.append(wev)
            sum_bd.append(float(p[b] + p[d]))
        conflict_out[name] = {
            "mean_agreement": float(np.mean(a_vals)),
            "mean_w_ev": float(np.mean(w_vals)),
            "mean_p_bd": float(np.mean(sum_bd)),
        }

        # Missing-cue controls
        for cond in ("no_a", "a_only_distractors"):
            tvs, wevs = [], []
            for arr, b, d, base, reads, p_nat, r, m in missing_cases[cond]:
                _, p, wev, _ = apply_gated_event(model, arr, base, reads, E, r, m, alpha_max, power)
                tvs.append(0.5 * float(np.abs(p - p_nat).sum()))
                wevs.append(wev)
            missing_out[cond][name] = {
                "mean_w_ev": float(np.mean(wevs)),
                "p95_w_ev": float(np.percentile(wevs, 95)),
                "mean_tv_vs_native": float(np.mean(tvs)),
            }

    return {
        "single_match": single_out,
        "paired_standard": paired_out,
        "conflict_same_cue": conflict_out,
        "missing_cue": missing_out,
    }


def eval_heldout(model, E, configs):
    _, held = split(CORPUS_PATH)
    rows = encode(held, model.terms)
    eval_cases = list(cases(rows))
    n = len(eval_cases)

    names = ["arm0"] + [c[0] for c in configs]
    losses = {v: np.zeros(n, dtype=np.float64) for v in names}
    top32 = {v: np.zeros(n, dtype=bool) for v in names}
    m_vals = np.zeros(n, dtype=np.float64)
    w_ev_means = {c[0]: 0.0 for c in configs}
    repeated_mask = np.zeros(n, dtype=bool)

    for idx, (prefix, target) in enumerate(eval_cases):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        repeated_mask[idx] = bool(np.any(x == target))
        base, reads = model.inspect(x)
        r, m, *_ = pass1_state(x, E)
        m_vals[idx] = m

        p0 = model.invention.apply(x, base, combine(base, reads, ROUTED))
        losses["arm0"][idx] = -np.log2(p0[target])
        top32["arm0"][idx] = (p0 > p0[target]).sum() < 32

        for name, alpha_max, power in configs:
            _, p, wev, _ = apply_gated_event(model, x, base, reads, E, r, m, alpha_max, power)
            losses[name][idx] = -np.log2(p[target])
            top32[name][idx] = (p > p[target]).sum() < 32
            w_ev_means[name] += wev

    base_loss = losses["arm0"]
    active = m_vals > 0.5
    out = {
        "n_poems": len(held),
        "n_targets": n,
        "active_count": int(active.sum()),
        "activation_rate": float(active.mean()),
        "variants": {},
    }
    for v in names:
        lv = losses[v]
        out["variants"][v] = {
            "overall_bits": float(lv.mean()),
            "delta_bits": float((lv - base_loss).mean()),
            "repeated_bits": float(lv[repeated_mask].mean()),
            "new_bits": float(lv[~repeated_mask].mean()),
            "top32": float(top32[v].mean()),
            "active_bits": float(lv[active].mean()),
            "active_delta_bits": float((lv[active] - base_loss[active]).mean()),
            "inactive_delta_bits": float((lv[~active] - base_loss[~active]).mean()),
            "mean_w_ev": (w_ev_means[v] / n) if v in w_ev_means else 0.0,
        }
    return out


def main():
    configs = [
        ("g0_a10", 0.10, 0),
        ("g0_a20", 0.20, 0),
        ("g0_a35", 0.35, 0),
        ("g0_a50", 0.50, 0),
        ("g2_a20", 0.20, 2),
        ("g2_a35", 0.35, 2),
        ("g2_a50", 0.50, 2),
        ("g2_a70", 0.70, 2),
    ]
    with np.load(WEIGHTS_PATH) as bank:
        model = Model(bank)
        E = unit_rows(bank["embedding"])
        prov = provenance(bank)

    results = {
        "provenance": prov,
        "synthetic": eval_synthetic(model, E, configs),
        "heldout": eval_heldout(model, E, configs),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    print("=== Single-Match (256) & Paired-Cue Standard (256) & Conflict (256) ===")
    for name in ["arm0"] + [c[0] for c in configs]:
        sm = results["synthetic"]["single_match"][name]
        if name == "arm0":
            print(f"{name:8} single_top1={sm['top1_rate']:.2%} pb={sm['mean_pb']:.4f}")
        else:
            pr = results["synthetic"]["paired_standard"][name]
            cf = results["synthetic"]["conflict_same_cue"][name]
            mc = results["synthetic"]["missing_cue"]["a_only_distractors"][name]
            print(
                f"{name:8} single_top1={sm['top1_rate']:.2%} pb={sm['mean_pb']:.4f} | "
                f"paired={pr['follows']:3d} mgn={pr['mean_margin']:+.4f} | "
                f"conf_w={cf['mean_w_ev']:.3f} (a={cf['mean_agreement']:.3f}) | "
                f"a_only_tv={mc['mean_tv_vs_native']:.5f}"
            )

    print("\n=== Held-out (38 poems, 7627 targets) ===")
    for k, v in results["heldout"]["variants"].items():
        print(
            f"{k:8} bits={v['overall_bits']:.4f} ({v['delta_bits']:+.4f}) "
            f"rep={v['repeated_bits']:.4f} top32={v['top32']:.2%} "
            f"act_d={v['active_delta_bits']:+.4f} inact_d={v['inactive_delta_bits']:+.4f}"
        )


if __name__ == "__main__":
    main()
