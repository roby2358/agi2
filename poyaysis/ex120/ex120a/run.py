"""ex120a: Broader occurrence-preserving addressing (occ-address-iph6)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

WHITMAN_DIR = Path("/work/whitman")
EX119_DIR = Path(__file__).resolve().parent.parent.parent / "ex119"
EX120_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent

if str(WHITMAN_DIR) not in sys.path:
    sys.path.insert(0, str(WHITMAN_DIR))

from compiler import MODEL as WEIGHTS_PATH, encode, split  # noqa: E402
from model import (  # noqa: E402
    EVENT_BETA,
    EVENT_EPS,
    EVENT_SINK,
    WINDOW,
    Model,
    _softmax,
    cases,
    combine,
    routes,
)

_s0 = importlib.util.spec_from_file_location("ex119_base", EX119_DIR / "run.py")
_ex119 = importlib.util.module_from_spec(_s0)
_s0.loader.exec_module(_ex119)

_s120 = importlib.util.spec_from_file_location("ex120_base", EX120_DIR / "run.py")
_ex120 = importlib.util.module_from_spec(_s120)
_s120.loader.exec_module(_ex120)

CORPUS_PATH = _ex119.CORPUS_PATH
base_prefixes = _ex119.base_prefixes
build_condition_pair = _ex119.build_condition_pair
paired_stats = _ex119.paired_stats
provenance = _ex119.provenance
event_saturation_factor = _ex120.event_saturation_factor
PROMPTS = _ex120.PROMPTS
SEEDS = _ex120.SEEDS
GEN_LEN = _ex120.GEN_LEN
distinct_n = _ex120.distinct_n
repeated_4gram_frac = _ex120.repeated_4gram_frac
longest_repeated_span = _ex120.longest_repeated_span

CONV4_W = np.array([1.0, 0.7, 0.4, 0.2], dtype=np.float64)


def _state_from_scores(e, succ, c, beta=EVENT_BETA, s0=EVENT_SINK):
    dim = e.shape[1]
    if not len(c):
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0
    logits = np.empty(len(c) + 1, dtype=np.float64)
    logits[0] = s0
    logits[1:] = beta * c
    w = _softmax(logits)[1:]
    m = float(w.sum())
    if m <= EVENT_EPS:
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0
    r = w @ e[succ]
    a = min(1.0, float(np.linalg.norm(r / m)))
    return r, m, a


def state_two_tok(model, x):
    return model.event_state(x)


def state_content_anchor(model, x, lookback=8):
    """Key on (most recent content word within lookback, current word)."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    e = model.event_unit
    dim = e.shape[1]
    if len(x) < 3 or not x[-1] or not x[-2]:
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0
    cmask = model.forward.content_mask

    # Precompute nearest preceding content token (fallback to i-1) for every pos >= 1
    anchor = np.zeros(len(x), dtype=int)
    last_c = 0
    last_c_pos = -999
    for i in range(1, len(x)):
        prev = x[i - 1]
        if prev != 0 and cmask[prev]:
            last_c = prev
            last_c_pos = i - 1
        anchor[i] = last_c if (i - last_c_pos <= lookback and last_c != 0) else prev

    q_anc = anchor[-1]
    if q_anc == 0:
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0

    # Valid occurrences i in 1..L-2
    anc_i = anchor[1:-1]
    center = x[1:-1]
    succ = x[2:]
    valid = (anc_i != 0) & (center != 0) & (succ != 0)
    if not valid.any():
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0
    c = (e[anc_i[valid]] @ e[q_anc]) + (e[center[valid]] @ e[x[-1]])
    return _state_from_scores(e, succ[valid], c)


def state_conv4(model, x):
    """4-tap causal weighted local-context key (scaled to [0, 2])."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    e = model.event_unit
    dim = e.shape[1]
    if len(x) < 3 or not x[-1]:
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0

    # Build 4-tap local context vectors for positions 1..L-1
    ex = e[x]  # (L, 256), row 0 is already 0
    ctx = CONV4_W[0] * ex
    for d in range(1, 4):
        if len(x) > d:
            ctx[d:] += CONV4_W[d] * ex[:-d]
    norms = np.linalg.norm(ctx, axis=1, keepdims=True).clip(1e-12)
    ctx = ctx / norms

    q = ctx[-1]
    valid = (x[1:-1] != 0) & (x[2:] != 0)
    if not valid.any():
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0
    k = ctx[1:-1][valid]
    succ = x[2:][valid]
    c = 2.0 * (k @ q)
    return _state_from_scores(e, succ, c)


def state_two_step_gapped(model, x, gap_penalty=0.15):
    """Occurrence-preserving two-step read: X -> A -> B (gap 1) or X -> _ -> A -> B (gap 2)."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    e = model.event_unit
    dim = e.shape[1]
    if len(x) < 3 or not x[-1] or not x[-2]:
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0

    # Gap 1: (x[i-1], x[i]) -> x[i+1]
    l1, c1, s1 = x[:-2], x[1:-1], x[2:]
    v1 = (l1 != 0) & (c1 != 0) & (s1 != 0)
    scores_list = []
    succ_list = []
    if v1.any():
        scores_list.append((e[l1[v1]] @ e[x[-2]]) + (e[c1[v1]] @ e[x[-1]]))
        succ_list.append(s1[v1])

    # Gap 2: (x[i-2], x[i]) -> x[i+1] with gap_penalty
    if len(x) >= 4:
        l2, c2, s2 = x[:-3], x[2:-1], x[3:]
        v2 = (l2 != 0) & (c2 != 0) & (s2 != 0)
        if v2.any():
            scores_list.append((e[l2[v2]] @ e[x[-2]]) + (e[c2[v2]] @ e[x[-1]]) - gap_penalty)
            succ_list.append(s2[v2])

    if not scores_list:
        return np.zeros(dim, dtype=np.float64), 0.0, 0.0
    return _state_from_scores(e, np.concatenate(succ_list), np.concatenate(scores_list))


STATE_FNS = {
    "two_tok": state_two_tok,
    "content_anchor": state_content_anchor,
    "conv4": state_conv4,
    "two_step": state_two_step_gapped,
}


def predict_variant(model, x, state_fn, sat_damp=False):
    x_win = np.asarray(x[-WINDOW:], dtype=int)
    score = model.logp.copy().astype(np.float64)
    for k, token in enumerate(x_win[::-1][:4]):
        score += model.lags[k][token] / (k + 1)
    score += model.forward.score(x_win)
    base = np.exp(score - np.max(score))
    base /= base.sum()

    ptr = model.pointer(x_win)
    r, m, a = state_fn(model, x_win)
    m_eff = 0.0 if m <= EVENT_EPS else m
    sat = event_saturation_factor(model, x_win, r, m_eff) if sat_damp else 1.0
    m_use = m_eff * sat
    ptr = (1.0 - m_use) * ptr
    ev = (
        (m_use * a * a) * model.event_decode(x_win, r, m_eff)
        if m_use > EVENT_EPS
        else np.zeros(len(score), dtype=np.float64)
    )
    reads = np.array([ptr, *routes(x_win, 1, len(score)), *routes(x_win, 2, len(score)), ev])
    combined = combine(base, reads, model.routed)
    final = model.invention.apply(x_win, base, combined)
    return final, m_use


def eval_synthetic(model):
    vocab_size = len(model.terms)
    prefixes = list(base_prefixes(vocab_size))
    out = {"standard": {}, "a_only_distractors": {}}

    std_pairs = [build_condition_pair(raw, "standard") for raw in prefixes]
    aonly_pairs = [build_condition_pair(raw, "a_only_distractors") for raw in prefixes]

    for name, fn in STATE_FNS.items():
        px_l, py_l, bs, ds, ms = [], [], [], [], []
        for x_x, x_y, b, d in std_pairs:
            px, mx = predict_variant(model, x_x, fn)
            py, my = predict_variant(model, x_y, fn)
            px_l.append(px)
            py_l.append(py)
            bs.append(b)
            ds.append(d)
            ms.extend([mx, my])
        st = paired_stats(px_l, py_l, bs, ds)
        st["mean_m"] = float(np.mean(ms))
        out["standard"][name] = st

        a_ms = []
        for x_x, x_y, _, _ in aonly_pairs:
            _, mx = predict_variant(model, x_x, fn)
            _, my = predict_variant(model, x_y, fn)
            a_ms.extend([mx, my])
        a_ms = np.asarray(a_ms)
        out["a_only_distractors"][name] = {
            "mean_m": float(a_ms.mean()),
            "false_activation_rate": float((a_ms > 0.5).mean()),
        }
    return out


def eval_heldout(model_off, model_on):
    _, held = split(CORPUS_PATH)
    rows = encode(held, model_off.terms)
    eval_cases = list(cases(rows))
    n = len(eval_cases)

    names = ["native_off"] + list(STATE_FNS.keys())
    losses = {k: np.zeros(n, dtype=np.float64) for k in names}
    top32 = {k: np.zeros(n, dtype=bool) for k in names}
    m_vals = {k: np.zeros(n, dtype=np.float64) for k in STATE_FNS}
    rep_mask = np.zeros(n, dtype=bool)

    for idx, (prefix, target) in enumerate(eval_cases):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        rep_mask[idx] = bool(np.any(x == target))
        p0 = model_off.predict(x)
        losses["native_off"][idx] = -np.log2(p0[target])
        top32["native_off"][idx] = (p0 > p0[target]).sum() < 32

        for name, fn in STATE_FNS.items():
            p, m = predict_variant(model_on, x, fn)
            losses[name][idx] = -np.log2(p[target])
            top32[name][idx] = (p > p[target]).sum() < 32
            m_vals[name][idx] = m

    base = losses["native_off"]
    out = {"n_targets": n, "variants": {}}
    for k in names:
        lv = losses[k]
        entry = {
            "overall_bits": float(lv.mean()),
            "delta_bits": float((lv - base).mean()),
            "repeated_bits": float(lv[rep_mask].mean()),
            "new_bits": float(lv[~rep_mask].mean()),
            "top32": float(top32[k].mean()),
        }
        if k in m_vals:
            mv = m_vals[k]
            act = mv > 0.5
            entry["mean_m"] = float(mv.mean())
            entry["activation_rate"] = float(act.mean())
            entry["active_delta_bits"] = float((lv[act] - base[act]).mean()) if act.any() else None
        out["variants"][k] = entry
    return out


def eval_generation_best(model_on, name, fn):
    out = {}
    for sat_label, sat in (("no_sat", False), ("with_sat", True)):
        d2, d4, r4, lrs, ms = [], [], [], [], []
        for prompt in PROMPTS:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                ids = [model_on.index.get(w, 0) for w in prompt]
                m_run = []
                for _ in range(GEN_LEN):
                    p, m_use = predict_variant(model_on, ids, fn, sat_damp=sat)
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
        out[f"{name}_{sat_label}"] = {
            "distinct_2": float(np.mean(d2)),
            "distinct_4": float(np.mean(d4)),
            "repeated_4gram_frac": float(np.mean(r4)),
            "mean_longest_span": float(np.mean(lrs)),
            "max_longest_span": int(np.max(lrs)),
            "mean_event_m": float(np.mean(ms)),
        }
    return out


def main():
    with np.load(WEIGHTS_PATH) as bank:
        m_off = Model(bank, event_weight=0.0)
        m_on = Model(bank, event_weight=0.20)
        prov = provenance(bank)

    syn = eval_synthetic(m_on)
    ho = eval_heldout(m_off, m_on)
    best_name = min(STATE_FNS.keys(), key=lambda k: ho["variants"][k]["overall_bits"])
    gen = eval_generation_best(m_on, best_name, STATE_FNS[best_name])

    results = {
        "provenance": prov,
        "synthetic": syn,
        "heldout": ho,
        "generation_best": gen,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    print("=== Synthetic Standard (256 pairs) & A-only Distractors ===")
    for k in STATE_FNS:
        s = syn["standard"][k]
        a = syn["a_only_distractors"][k]
        print(
            f"{k:15} fol={s['follows']:3d} mgn={s['mean_margin']:+.5f} m={s['mean_m']:.4f} | "
            f"a_only_m={a['mean_m']:.4f} false_act={a['false_activation_rate']:.2%}"
        )
    print("\n=== Held-out (38 poems, 7627 targets) ===")
    for k, v in ho["variants"].items():
        act = f"{v['activation_rate']:.2%}" if "activation_rate" in v else "   N/A"
        ad = f"{v['active_delta_bits']:+.4f}" if v.get("active_delta_bits") is not None else "    N/A"
        print(
            f"{k:15} bits={v['overall_bits']:.4f} ({v['delta_bits']:+.4f}) "
            f"rep={v['repeated_bits']:.4f} top32={v['top32']:.2%} act={act} act_d={ad}"
        )
    print(f"\n=== Free Generation (best={best_name}) ===")
    for k, v in gen.items():
        print(
            f"{k:24} d2={v['distinct_2']:.4f} d4={v['distinct_4']:.4f} "
            f"rep4={v['repeated_4gram_frac']:.4f} mean_span={v['mean_longest_span']:.2f} "
            f"max_span={v['max_longest_span']:2d} mean_m={v['mean_event_m']:.4f}"
        )


if __name__ == "__main__":
    main()
