"""ex117g (Examination): Does the existing predictive state know WHEN to retrieve?

Teacher-forced 3-way diagnostic across held-out 512 openings + 512 full windows:
  1. recurring_content: gold next token is a content word present in prefix[-WINDOW:]
  2. new_content:       gold next token is a content word NOT in prefix[-WINDOW:]
  3. function_punct:    gold next token is a function word or punctuation
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX117E = Path(__file__).resolve().parent.parent / "ex117e"
EX117A = Path(__file__).resolve().parent.parent / "ex117a"
EX117 = Path(__file__).resolve().parent.parent
for p in (EX117E, EX117A, EX117):
    sys.path.insert(0, str(p))

from bridge import WINDOW
from dialogue import START, segments
from kappa_loop import head1_scores, head2_id_boost, is_content, load_model

ROOT = Path(__file__).resolve().parent
BUCKETS = ("recurring_content", "new_content", "function_punct")
SIGNALS = (
    "gate_mass",
    "max_align",
    "base_entropy",
    "base_content_prob",
    "base_prefix_prob",
    "syn_compat_rate",
)


def auc_fast(pos, neg):
    """Mann-Whitney U / ROC-AUC between two 1D arrays."""
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    # Handle ties with average rank
    sorted_vals = combined[order]
    n = len(combined)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    u = ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def diagnose(model, cases):
    data = {b: {s: [] for s in SIGNALS} for b in BUCKETS}
    content_mask_cache = {}

    for story, split in cases:
        context = story[:split]
        prefix = [w for row in context for w in row]
        turns = [model.observe(row) for row in context[-4:]]
        target = model.project(model.context(turns), np.arange(len(model.keys)))

        h1 = head1_scores(
            model, prefix, mode="kappa", kappa_map=model.kappa_t1, scale=model.kappa_scale
        )
        if h1 is None:
            continue
        kept, _, _, dests, _, log_alpha = h1
        pref_content = {w for _, w, _, _ in kept}

        # Top-8 unique open-item words
        order = np.argsort(log_alpha)[::-1]
        top8 = []
        seen_w = set()
        for idx in order:
            w = kept[idx][1]
            if w not in seen_w:
                seen_w.add(w)
                top8.append(w)
            if len(top8) >= 8:
                break

        nxt = story[split]
        ctx = [START, START]
        for i, gold in enumerate(nxt):
            if gold in pref_content:
                bucket = "recurring_content"
            elif is_content(model, gold):
                bucket = "new_content"
            else:
                bucket = "function_punct"

            key = tuple(ctx[-2:])
            used_key = key if key in model.banks else key[-1:]
            if used_key not in model.banks:
                ctx.append(gold)
                continue
            terms, keys, bias, ids = model.banks[used_key]
            sp = model.stream.prediction((prefix + nxt[:i])[-WINDOW:])

            # Base decoder distribution
            logits = keys @ (4 * target) + bias + 3 * (model.bridge.dest[ids] @ sp)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()

            entropy = float(-(probs * np.log(probs + 1e-12)).sum())
            if used_key not in content_mask_cache:
                content_mask_cache[used_key] = np.array(
                    [is_content(model, w) for w in terms], dtype=bool
                )
            cmask = content_mask_cache[used_key]
            base_content_p = float(probs[cmask].sum())
            pmask = np.array([w in pref_content for w in terms], dtype=bool)
            base_prefix_p = float(probs[pmask].sum())

            # Head 2 signals
            _, gate_mass = head2_id_boost(h1, sp)
            max_align = float((dests @ sp).max())

            # 1-token syntactic compatibility rate of top-8 open items
            c1 = model.full_counts.get(used_key[-1:])
            if c1 is not None and top8:
                syn_rate = float(np.mean([1.0 if w in c1 else 0.0 for w in top8]))
            else:
                syn_rate = 0.0

            d = data[bucket]
            d["gate_mass"].append(gate_mass)
            d["max_align"].append(max_align)
            d["base_entropy"].append(entropy)
            d["base_content_prob"].append(base_content_p)
            d["base_prefix_prob"].append(base_prefix_p)
            d["syn_compat_rate"].append(syn_rate)

            ctx.append(gold)

    counts = {b: len(data[b]["gate_mass"]) for b in BUCKETS}
    means = {
        b: {s: float(np.mean(data[b][s])) for s in SIGNALS}
        for b in BUCKETS
    }
    aucs = {}
    for s in SIGNALS:
        rec = np.array(data["recurring_content"][s])
        new = np.array(data["new_content"][s])
        fnc = np.array(data["function_punct"][s])
        oth = np.concatenate([new, fnc])
        aucs[s] = {
            "rec_vs_func": round(auc_fast(rec, fnc), 4),
            "rec_vs_new": round(auc_fast(rec, new), 4),
            "rec_vs_all": round(auc_fast(rec, oth), 4),
        }
    return {"counts": counts, "means": means, "aucs": aucs}


def full_windows(stream):
    for text in stream:
        story = segments(text)
        length = 0
        for i, row in enumerate(story[:-2], 1):
            length += len(row)
            if length >= WINDOW:
                yield story, i
                break


def main():
    model, stream = load_model()
    cases = list(islice((rows for s in stream if len(rows := segments(s)) >= 5), 512))
    opening_cases = [(s, 3) for s in cases]
    full_cases = list(islice(full_windows(stream), 512))

    res_open = diagnose(model, opening_cases)
    res_full = diagnose(model, full_cases)
    results = {"opening": res_open, "full_window": res_full}
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    for label, res in (("opening", res_open), ("full_window", res_full)):
        print(f"\n=== [{label}] counts={res['counts']} ===")
        print(f"  {'signal':18s} | {'rec_cont':>8s} {'new_cont':>8s} {'func_pnc':>8s} | {'vs_func':>7s} {'vs_new':>7s} {'vs_all':>7s}")
        for s in SIGNALS:
            m = res["means"]
            a = res["aucs"][s]
            print(
                f"  {s:18s} | {m['recurring_content'][s]:8.4f} {m['new_content'][s]:8.4f} {m['function_punct'][s]:8.4f} | "
                f"{a['rec_vs_func']:7.4f} {a['rec_vs_new']:7.4f} {a['rec_vs_all']:7.4f}"
            )


if __name__ == "__main__":
    main()
