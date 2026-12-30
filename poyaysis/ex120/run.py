"""ex120: In-model suppression (negative/erase writes) for Whitman (inmodel-supp-ppvt)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

WHITMAN_DIR = Path("/work/whitman")
EX119_DIR = Path(__file__).resolve().parent.parent / "ex119"
EX119C_DIR = EX119_DIR / "ex119c"
OUT_DIR = Path(__file__).resolve().parent

if str(WHITMAN_DIR) not in sys.path:
    sys.path.insert(0, str(WHITMAN_DIR))

from compiler import MODEL as WEIGHTS_PATH, encode, split  # noqa: E402
from model import EVENT_EPS, WINDOW, Model, cases, combine  # noqa: E402

_s0 = importlib.util.spec_from_file_location("ex119_base", EX119_DIR / "run.py")
_ex119 = importlib.util.module_from_spec(_s0)
_s0.loader.exec_module(_ex119)

_sc = importlib.util.spec_from_file_location("ex119c_base", EX119C_DIR / "run.py")
_ex119c = importlib.util.module_from_spec(_sc)
_sc.loader.exec_module(_ex119c)

CORPUS_PATH = _ex119.CORPUS_PATH
base_prefixes = _ex119.base_prefixes
build_condition_pair = _ex119.build_condition_pair
paired_stats = _ex119.paired_stats
provenance = _ex119.provenance

PROMPTS = _ex119c.PROMPTS
SEEDS = _ex119c.SEEDS
GEN_LEN = _ex119c.GEN_LEN
distinct_n = _ex119c.distinct_n
repeated_4gram_frac = _ex119c.repeated_4gram_frac
longest_repeated_span = _ex119c.longest_repeated_span


def incompatible_erase_vector(model, x):
    """Find successors of x[-1] under *other* preceding cues (left != x[-2])."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    dim = model.event_unit.shape[1]
    if len(x) < 3 or not x[-1] or not x[-2]:
        return np.zeros(dim, dtype=np.float64), 0.0
    left, center, succ = x[:-2], x[1:-1], x[2:]
    incomp = (center == x[-1]) & (left != 0) & (left != x[-2]) & (succ != 0)
    if not incomp.any():
        return np.zeros(dim, dtype=np.float64), 0.0
    # Exclude successors that also match the active cue (x[-2], x[-1])
    match = (center == x[-1]) & (left == x[-2]) & (succ != 0)
    if match.any():
        matched_set = set(int(s) for s in succ[match])
        incomp_succ = np.array([s for s in succ[incomp] if int(s) not in matched_set], dtype=int)
    else:
        incomp_succ = succ[incomp]
    if not len(incomp_succ):
        return np.zeros(dim, dtype=np.float64), 0.0
    r_incomp = model.event_unit[incomp_succ].mean(axis=0)
    return r_incomp, 1.0


def event_saturation_factor(model, x, r, m, recent_window=32):
    """Check if the retrieved continuation r/m was already emitted recently (loop damping)."""
    if m <= EVENT_EPS:
        return 1.0
    x = np.asarray(x[-WINDOW:], dtype=int)
    recent = x[-recent_window:]
    recent = recent[recent != 0]
    if not len(recent):
        return 1.0
    q = r / m
    qn = float(np.linalg.norm(q))
    if qn <= EVENT_EPS:
        return 1.0
    max_cos = float(np.max(model.event_unit[recent] @ (q / qn)))
    # Smoothly damp event write when retrieved continuation already appeared in recent window
    if max_cos > 0.90:
        return 0.0
    return 1.0


def predict_with_suppression(
    model,
    prefix,
    incomp_lambda=0.0,
    sat_damp=False,
    recent_vec_lambda=0.0,
):
    """Forward pass with optional in-model negative/erase writes."""
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = model.logp.copy().astype(np.float64)
    for k, token in enumerate(x[::-1][:4]):
        score += model.lags[k][token] / (k + 1)
    score += model.forward.score(x)

    # 1. Incompatible-branch negative logit write (selective suppression)
    if incomp_lambda > 0.0:
        r_incomp, has_incomp = incompatible_erase_vector(model, x)
        if has_incomp > 0.0:
            neg = incomp_lambda * (model.event_unit @ r_incomp)
            neg[0] = 0.0
            score -= neg

    # 2. Recent-token vector erase write
    if recent_vec_lambda > 0.0 and len(x):
        rec = x[-8:]
        rec = rec[rec != 0]
        if len(rec):
            r_rec = model.event_unit[rec].mean(axis=0)
            neg = recent_vec_lambda * (model.event_unit @ r_rec)
            neg[0] = 0.0
            score -= neg

    base = np.exp(score - np.max(score))
    base /= base.sum()

    # Routes (using model's native event_state / event_decode)
    ptr = model.pointer(x)
    if model.event_weight > 0.0:
        r, m, a = model.event_state(x)
        m_eff = 0.0 if m <= EVENT_EPS else m
        sat = event_saturation_factor(model, x, r, m_eff) if sat_damp else 1.0
        m_use = m_eff * sat
        ptr = (1.0 - m_use) * ptr
        ev = (m_use * a * a) * model.event_decode(x, r, m_eff) if m_use > EVENT_EPS else np.zeros(len(score))
    else:
        ev = np.zeros(len(score), dtype=np.float64)
        m_use = 0.0

    from model import routes  # noqa: E402

    reads = np.array([ptr, *routes(x, 1, len(score)), *routes(x, 2, len(score)), ev])
    combined = combine(base, reads, model.routed)
    final = model.invention.apply(x, base, combined)
    return final, m_use


def eval_selective_suppression(model_on):
    """INKY_MATH item 4: remove & restore negative write; check incompatible vs unrelated."""
    vocab_size = len(model_on.terms)
    prefixes = list(base_prefixes(vocab_size))
    out = {}
    for lam in (0.0, 1.0, 2.0, 4.0):
        p_tgt, p_inc, p_unrel = [], [], []
        px_l, py_l, bs, ds = [], [], [], []
        for raw in prefixes:
            x_x, x_y, b, d = build_condition_pair(raw, "standard")
            u = int(x_x[-30])  # unrelated prefix word
            px, _ = predict_with_suppression(model_on, x_x, incomp_lambda=lam)
            py, _ = predict_with_suppression(model_on, x_y, incomp_lambda=lam)
            px_l.append(px)
            py_l.append(py)
            bs.append(b)
            ds.append(d)
            p_tgt.extend([float(px[b]), float(py[d])])
            p_inc.extend([float(px[d]), float(py[b])])
            p_unrel.extend([float(px[u]), float(py[u])])
        st = paired_stats(px_l, py_l, bs, ds)
        out[f"lam_{lam:.1f}"] = {
            "mean_p_target": float(np.mean(p_tgt)),
            "mean_p_incomp": float(np.mean(p_inc)),
            "mean_p_unrelated": float(np.mean(p_unrel)),
            "follows": st["follows"],
            "mean_margin": st["mean_margin"],
        }
    return out


def eval_generation(model_off, model_on):
    configs = [
        ("native_off", model_off, 0.0, False, 0.0),
        ("event_20", model_on, 0.0, False, 0.0),
        ("ev20_sat", model_on, 0.0, True, 0.0),
        ("ev20_inc2", model_on, 2.0, False, 0.0),
        ("ev20_sat_inc2", model_on, 2.0, True, 0.0),
        ("ev20_rec1", model_on, 0.0, False, 1.0),
    ]
    out = {}
    for name, m_obj, inc_l, sat, rec_l in configs:
        d2, d4, r4, lrs, ms = [], [], [], [], []
        for prompt in PROMPTS:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                ids = [m_obj.index.get(w, 0) for w in prompt]
                m_run = []
                for _ in range(GEN_LEN):
                    p, m_use = predict_with_suppression(
                        m_obj, ids, incomp_lambda=inc_l, sat_damp=sat, recent_vec_lambda=rec_l
                    )
                    m_run.append(m_use)
                    p = p.copy()
                    p[ids[-8:]] *= 0.5
                    top = np.argsort(-p, kind="stable")[:32]
                    ids.append(int(rng.choice(top, p=p[top] / p[top].sum())))
                toks = ids[len(prompt) :]
                d2.append(distinct_n(toks, 2))
                d4.append(distinct_n(toks, 4))
                r4.append(repeated_4gram_frac(toks))
                lrs.append(longest_repeated_span(toks))
                ms.append(float(np.mean(m_run)))
        out[name] = {
            "distinct_2": float(np.mean(d2)),
            "distinct_4": float(np.mean(d4)),
            "repeated_4gram_frac": float(np.mean(r4)),
            "mean_longest_span": float(np.mean(lrs)),
            "max_longest_span": int(np.max(lrs)),
            "mean_event_m": float(np.mean(ms)),
        }
    return out


def eval_heldout(model_off, model_on):
    _, held = split(CORPUS_PATH)
    rows = encode(held, model_off.terms)
    eval_cases = list(cases(rows))
    n = len(eval_cases)
    configs = [
        ("native_off", model_off, 0.0, False, 0.0),
        ("event_20", model_on, 0.0, False, 0.0),
        ("ev20_sat", model_on, 0.0, True, 0.0),
        ("ev20_inc2", model_on, 2.0, False, 0.0),
        ("ev20_sat_inc2", model_on, 2.0, True, 0.0),
        ("ev20_rec1", model_on, 0.0, False, 1.0),
    ]
    losses = {c[0]: np.zeros(n, dtype=np.float64) for c in configs}
    top32 = {c[0]: np.zeros(n, dtype=bool) for c in configs}
    rep_mask = np.zeros(n, dtype=bool)

    for idx, (prefix, target) in enumerate(eval_cases):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        rep_mask[idx] = bool(np.any(x == target))
        for name, m_obj, inc_l, sat, rec_l in configs:
            p, _ = predict_with_suppression(
                m_obj, x, incomp_lambda=inc_l, sat_damp=sat, recent_vec_lambda=rec_l
            )
            losses[name][idx] = -np.log2(p[target])
            top32[name][idx] = (p > p[target]).sum() < 32

    base = losses["native_off"]
    out = {"n_targets": n, "variants": {}}
    for name, *_ in configs:
        lv = losses[name]
        out["variants"][name] = {
            "overall_bits": float(lv.mean()),
            "delta_bits": float((lv - base).mean()),
            "repeated_bits": float(lv[rep_mask].mean()),
            "new_bits": float(lv[~rep_mask].mean()),
            "top32": float(top32[name].mean()),
        }
    return out


def main():
    with np.load(WEIGHTS_PATH) as bank:
        m_off = Model(bank, event_weight=0.0)
        m_on = Model(bank, event_weight=0.20)
        prov = provenance(bank)

    results = {
        "provenance": prov,
        "selective_suppression": eval_selective_suppression(m_on),
        "generation": eval_generation(m_off, m_on),
        "heldout": eval_heldout(m_off, m_on),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    print("=== Selective Suppression Probe (256 paired-cue) ===")
    for k, v in results["selective_suppression"].items():
        print(
            f"{k:8} p_tgt={v['mean_p_target']:.5f} p_inc={v['mean_p_incomp']:.5f} "
            f"p_unrel={v['mean_p_unrelated']:.5f} fol={v['follows']:3d} mgn={v['mean_margin']:+.5f}"
        )
    print("\n=== Free Generation (8 prompts x 3 seeds x 256 tokens) ===")
    for k, v in results["generation"].items():
        print(
            f"{k:14} d2={v['distinct_2']:.4f} d4={v['distinct_4']:.4f} "
            f"rep4={v['repeated_4gram_frac']:.4f} mean_span={v['mean_longest_span']:.2f} "
            f"max_span={v['max_longest_span']:2d} mean_m={v['mean_event_m']:.4f}"
        )
    print("\n=== Held-out (38 poems, 7627 targets) ===")
    for k, v in results["heldout"]["variants"].items():
        print(
            f"{k:14} bits={v['overall_bits']:.4f} ({v['delta_bits']:+.4f}) "
            f"rep={v['repeated_bits']:.4f} new={v['new_bits']:.4f} top32={v['top32']:.2%}"
        )


if __name__ == "__main__":
    main()
