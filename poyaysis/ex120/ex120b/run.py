"""ex120b: Transition-count saturation check for default-ON checkpoint decision."""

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
from model import EVENT_EPS, WINDOW, Model, cases, combine, routes  # noqa: E402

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
PROMPTS = _ex120.PROMPTS
SEEDS = _ex120.SEEDS
GEN_LEN = _ex120.GEN_LEN
distinct_n = _ex120.distinct_n
repeated_4gram_frac = _ex120.repeated_4gram_frac
longest_repeated_span = _ex120.longest_repeated_span


def transition_repeat_count(x, succ_id):
    """Count completed identical transitions (x[-2], x[-1], succ_id) in visible window."""
    x = np.asarray(x[-WINDOW:], dtype=int)
    if len(x) < 3 or not x[-1] or not x[-2] or not succ_id:
        return 0
    return int(np.sum((x[:-2] == x[-2]) & (x[1:-1] == x[-1]) & (x[2:] == succ_id)))


def predict_count_sat(model, prefix, mode):
    """Predict with Pointer unchanged and event participation scaled by repeat-count mode."""
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = model.logp.copy().astype(np.float64)
    for k, token in enumerate(x[::-1][:4]):
        score += model.lags[k][token] / (k + 1)
    score += model.forward.score(x)
    base = np.exp(score - np.max(score))
    base /= base.sum()

    ptr = model.pointer(x)
    r, m, a = model.event_state(x)
    m_eff = 0.0 if m <= EVENT_EPS else m
    ptr = (1.0 - m_eff) * ptr

    if m_eff > EVENT_EPS:
        ev_dist = model.event_decode(x, r, m_eff)
        top_succ = int(np.argmax(ev_dist))
        n_b = transition_repeat_count(x, top_succ)
        if mode == "g2_a20":
            factor = 1.0
        elif mode == "count2":
            factor = 1.0 if n_b < 2 else 0.0
        elif mode == "count_decay":
            factor = 0.5 ** max(0, n_b - 1)
        else:
            raise ValueError(mode)
        ev = (m_eff * a * a * factor) * ev_dist
        m_used = m_eff * factor
    else:
        ev = np.zeros(len(score), dtype=np.float64)
        m_used = 0.0

    reads = np.array([ptr, *routes(x, 1, len(score)), *routes(x, 2, len(score)), ev])
    combined = combine(base, reads, model.routed)
    final = model.invention.apply(x, base, combined)
    return final, m_used


def main():
    modes = ["g2_a20", "count2", "count_decay"]
    with np.load(WEIGHTS_PATH) as bank:
        m_off = Model(bank, event_weight=0.0)
        m_on = Model(bank, event_weight=0.20)
        prov = provenance(bank)

    # 1. Paired-cue Standard (256 pairs)
    prefixes = list(base_prefixes(len(m_on.terms)))
    pairs = [build_condition_pair(raw, "standard") for raw in prefixes]
    paired = {}
    for mode in modes:
        px_l, py_l, bs, ds = [], [], [], []
        for x_x, x_y, b, d in pairs:
            px, _ = predict_count_sat(m_on, x_x, mode)
            py, _ = predict_count_sat(m_on, x_y, mode)
            px_l.append(px)
            py_l.append(py)
            bs.append(b)
            ds.append(d)
        paired[mode] = paired_stats(px_l, py_l, bs, ds)

    # 2. Held-out 38 poems
    _, held = split(CORPUS_PATH)
    rows = encode(held, m_off.terms)
    eval_cases = list(cases(rows))
    n = len(eval_cases)
    losses = {k: np.zeros(n, dtype=np.float64) for k in ["native_off"] + modes}
    for idx, (prefix, target) in enumerate(eval_cases):
        p0 = m_off.predict(prefix)
        losses["native_off"][idx] = -np.log2(p0[target])
        for mode in modes:
            p, _ = predict_count_sat(m_on, prefix, mode)
            losses[mode][idx] = -np.log2(p[target])
    heldout = {
        k: {
            "overall_bits": float(losses[k].mean()),
            "delta_bits": float((losses[k] - losses["native_off"]).mean()),
        }
        for k in ["native_off"] + modes
    }

    # 3. Free generation (8 prompts x 3 seeds x 256 tokens)
    gen = {}
    for mode in modes:
        d2, d4, r4, lrs, ms = [], [], [], [], []
        for prompt in PROMPTS:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                ids = [m_on.index.get(w, 0) for w in prompt]
                m_run = []
                for _ in range(GEN_LEN):
                    p, m_u = predict_count_sat(m_on, ids, mode)
                    m_run.append(m_u)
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
        gen[mode] = {
            "distinct_2": float(np.mean(d2)),
            "distinct_4": float(np.mean(d4)),
            "repeated_4gram_frac": float(np.mean(r4)),
            "mean_longest_span": float(np.mean(lrs)),
            "max_longest_span": int(np.max(lrs)),
            "mean_event_m": float(np.mean(ms)),
        }

    results = {"provenance": prov, "paired": paired, "heldout": heldout, "generation": gen}
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    print("=== Paired-Cue (256) ===")
    for k, v in paired.items():
        print(f"{k:12} fol={v['follows']:3d} mgn={v['mean_margin']:+.5f}")
    print("\n=== Held-out (38 poems, 7627 targets) ===")
    for k, v in heldout.items():
        print(f"{k:12} bits={v['overall_bits']:.4f} ({v['delta_bits']:+.4f})")
    print("\n=== Free Generation (8 x 3 x 256) ===")
    for k, v in gen.items():
        print(
            f"{k:12} d2={v['distinct_2']:.4f} d4={v['distinct_4']:.4f} "
            f"rep4={v['repeated_4gram_frac']:.4f} mean_span={v['mean_longest_span']:.2f} "
            f"max_span={v['max_longest_span']:2d} mean_m={v['mean_event_m']:.4f}"
        )


if __name__ == "__main__":
    main()
