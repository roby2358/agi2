"""ex119c: Pre-port verification gate for g2_a20 (frozen parameters)."""

import importlib.util
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

EX119_DIR = Path(__file__).resolve().parent.parent
EX119B_DIR = EX119_DIR / "ex119b"
OUT_DIR = Path(__file__).resolve().parent

_s0 = importlib.util.spec_from_file_location("ex119_base", EX119_DIR / "run.py")
_ex119 = importlib.util.module_from_spec(_s0)
_s0.loader.exec_module(_ex119)

_sb = importlib.util.spec_from_file_location("ex119b_base", EX119B_DIR / "run.py")
_ex119b = importlib.util.module_from_spec(_sb)
_sb.loader.exec_module(_ex119b)

CORPUS_PATH = _ex119.CORPUS_PATH
ROUTED = _ex119.ROUTED
WEIGHTS_PATH = _ex119.WEIGHTS_PATH
WINDOW = _ex119.WINDOW
Model = _ex119.Model
cases = _ex119.cases
combine = _ex119.combine
encode = _ex119.encode
pass1_state = _ex119.pass1_state
provenance = _ex119.provenance
split = _ex119.split
unit_rows = _ex119.unit_rows
apply_gated_event = _ex119b.apply_gated_event

PROMPTS = [
    ["i", "celebrate", "myself", "and", "sing", "myself"],
    ["when", "lilacs", "last", "in", "the", "dooryard", "bloomd"],
    ["out", "of", "the", "cradle", "endlessly", "rocking"],
    ["o", "captain", "my", "captain", "our", "fearful", "trip", "is", "done"],
    ["a", "child", "said", "what", "is", "the", "grass"],
    ["the", "night", "was", "dark", "and", "the", "sea", "was", "wide"],
    ["i", "hear", "america", "singing", "the", "varied", "carols"],
    ["crossing", "the", "river", "at", "sunset", "i", "watch", "the", "faces"],
]
SEEDS = [11, 29, 97]
GEN_LEN = 256


def distinct_n(tokens, n):
    if len(tokens) < n:
        return 1.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def repeated_4gram_frac(tokens):
    if len(tokens) < 4:
        return 0.0
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    counts = Counter(ngrams)
    return sum(c - 1 for c in counts.values() if c > 1) / len(ngrams)


def longest_repeated_span(tokens):
    n = len(tokens)
    best = 0
    for i in range(n):
        for j in range(i + 1, n):
            k = 0
            while j + k < n and tokens[i + k] == tokens[j + k]:
                k += 1
            if k > best:
                best = k
    return best


def generate_sample(model, E, prompt, length, seed, use_event):
    rng = np.random.default_rng(seed)
    ids = [model.index.get(w, 0) for w in prompt]
    ms = []
    for _ in range(length):
        if use_event:
            base, reads = model.inspect(ids)
            r, m, *_ = pass1_state(ids, E)
            ms.append(m)
            _, p, _, _ = apply_gated_event(model, ids, base, reads, E, r, m, 0.20, power=2)
        else:
            p = model.predict(ids)
        p = p.copy()
        p[ids[-8:]] *= 0.5
        top = np.argsort(-p, kind="stable")[:32]
        ids.append(int(rng.choice(top, p=p[top] / p[top].sum())))
    gen_ids = ids[len(prompt) :]
    return gen_ids, (float(np.mean(ms)) if ms else 0.0)


def eval_per_poem(model, E):
    _, held = split(CORPUS_PATH)
    rows = encode(held, model.terms)
    poem_deltas = []
    poem_totals = []
    all_base, all_ev, rep_mask = [], [], []

    for idx, row in enumerate(rows):
        p_cases = list(cases([row]))
        if not p_cases:
            continue
        l0, l1 = [], []
        for prefix, target in p_cases:
            x = np.asarray(prefix[-WINDOW:], dtype=int)
            rep_mask.append(bool(np.any(x == target)))
            base, reads = model.inspect(x)
            p0 = model.invention.apply(x, base, combine(base, reads, ROUTED))
            r, m, *_ = pass1_state(x, E)
            _, p1, _, _ = apply_gated_event(model, x, base, reads, E, r, m, 0.20, power=2)
            b0 = float(-np.log2(p0[target]))
            b1 = float(-np.log2(p1[target]))
            l0.append(b0)
            l1.append(b1)
            all_base.append(b0)
            all_ev.append(b1)
        d = float(np.mean(l1) - np.mean(l0))
        poem_deltas.append(d)
        poem_totals.append((idx, len(l0), float(np.sum(l1) - np.sum(l0)), d))

    all_base = np.asarray(all_base)
    all_ev = np.asarray(all_ev)
    rep_mask = np.asarray(rep_mask)
    deltas = np.asarray(poem_deltas)

    # Leave-best-poem-out (excluding the poem with largest total bit reduction)
    best_idx = min(range(len(poem_totals)), key=lambda i: poem_totals[i][2])
    total_n = len(all_base)
    best_n = poem_totals[best_idx][1]
    lbpo_delta = (float(np.sum(all_ev - all_base)) - poem_totals[best_idx][2]) / (total_n - best_n)

    return {
        "n_poems": len(poem_totals),
        "n_targets": total_n,
        "improved": int((deltas < -1e-9).sum()),
        "unchanged": int((np.abs(deltas) <= 1e-9).sum()),
        "regressed": int((deltas > 1e-9).sum()),
        "median_poem_delta": float(np.median(deltas)),
        "best_poem_delta": float(deltas.min()),
        "worst_poem_delta": float(deltas.max()),
        "overall_delta_bits": float((all_ev - all_base).mean()),
        "leave_best_poem_out_delta_bits": float(lbpo_delta),
        "repeated_delta_bits": float((all_ev[rep_mask] - all_base[rep_mask]).mean()),
        "new_delta_bits": float((all_ev[~rep_mask] - all_base[~rep_mask]).mean()),
    }


def eval_generation(model, E):
    out = {}
    for label, use_event in (("native", False), ("g2_a20", True)):
        d2, d4, r4, lrs, ms = [], [], [], [], []
        for prompt in PROMPTS:
            for seed in SEEDS:
                toks, mean_m = generate_sample(model, E, prompt, GEN_LEN, seed, use_event)
                d2.append(distinct_n(toks, 2))
                d4.append(distinct_n(toks, 4))
                r4.append(repeated_4gram_frac(toks))
                lrs.append(longest_repeated_span(toks))
                ms.append(mean_m)
        out[label] = {
            "n_samples": len(d2),
            "distinct_2": float(np.mean(d2)),
            "distinct_4": float(np.mean(d4)),
            "repeated_4gram_frac": float(np.mean(r4)),
            "mean_longest_span": float(np.mean(lrs)),
            "max_longest_span": int(np.max(lrs)),
            "mean_event_m": float(np.mean(ms)),
        }
    return out


def eval_benchmark(model, E):
    _, held = split(CORPUS_PATH)
    rows = encode(held, model.terms)
    sample_prefixes = [p for p, _ in list(cases(rows))[:500]]

    # Init overhead
    t0 = time.perf_counter()
    with np.load(WEIGHTS_PATH) as bank:
        _ = unit_rows(bank["embedding"])
    init_ms = (time.perf_counter() - t0) * 1000.0
    mem_mib = E.nbytes / (1024 * 1024)

    # Warmup
    for p in sample_prefixes[:20]:
        model.predict(p)
        base, reads = model.inspect(p)
        r, m, *_ = pass1_state(p, E)
        apply_gated_event(model, p, base, reads, E, r, m, 0.20, power=2)

    t0 = time.perf_counter()
    for p in sample_prefixes:
        model.predict(p)
    t_native = time.perf_counter() - t0

    t0 = time.perf_counter()
    for p in sample_prefixes:
        base, reads = model.inspect(p)
        r, m, *_ = pass1_state(p, E)
        apply_gated_event(model, p, base, reads, E, r, m, 0.20, power=2)
    t_event = time.perf_counter() - t0

    return {
        "n_prefixes": len(sample_prefixes),
        "event_unit_mib": float(mem_mib),
        "init_ms": float(init_ms),
        "native_ms_per_tok": float(t_native / len(sample_prefixes) * 1000.0),
        "event_ms_per_tok": float(t_event / len(sample_prefixes) * 1000.0),
        "runtime_ratio": float(t_event / t_native),
    }


def main():
    with np.load(WEIGHTS_PATH) as bank:
        model = Model(bank)
        E = unit_rows(bank["embedding"])
        prov = provenance(bank)

    results = {
        "provenance": prov,
        "per_poem": eval_per_poem(model, E),
        "generation": eval_generation(model, E),
        "benchmark": eval_benchmark(model, E),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")

    pp = results["per_poem"]
    print("=== Per-Poem Robustness (38 poems) ===")
    print(
        f"improved={pp['improved']} unchanged={pp['unchanged']} regressed={pp['regressed']} | "
        f"median={pp['median_poem_delta']:+.4f} best={pp['best_poem_delta']:+.4f} worst={pp['worst_poem_delta']:+.4f}"
    )
    print(
        f"overall={pp['overall_delta_bits']:+.4f} lbpo={pp['leave_best_poem_out_delta_bits']:+.4f} | "
        f"rep={pp['repeated_delta_bits']:+.4f} new={pp['new_delta_bits']:+.4f}"
    )
    print("\n=== Generation (8 prompts x 3 seeds x 256 tokens) ===")
    for k, v in results["generation"].items():
        print(
            f"{k:8} d2={v['distinct_2']:.4f} d4={v['distinct_4']:.4f} "
            f"rep4={v['repeated_4gram_frac']:.4f} mean_span={v['mean_longest_span']:.2f} "
            f"max_span={v['max_longest_span']:2d} mean_m={v['mean_event_m']:.4f}"
        )
    bm = results["benchmark"]
    print("\n=== Benchmark (500 prefixes) ===")
    print(
        f"mem={bm['event_unit_mib']:.2f} MiB | native={bm['native_ms_per_tok']:.3f} ms/tok | "
        f"event={bm['event_ms_per_tok']:.3f} ms/tok | ratio={bm['runtime_ratio']:.2f}x"
    )


if __name__ == "__main__":
    main()
