"""3-stage study for ex117e: Step 0 (kappa discovery), Step 1 (probes), Step 2 (2x2 factorial)."""

import json
import os
from itertools import islice
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from kappa_loop import (
    BUDGET,
    SPAN,
    START,
    WINDOW,
    KappaChat,
    head1_scores,
    is_content,
    load_model,
    render,
    segments,
)

ROOT = Path(__file__).resolve().parent
VARIANTS = ("A", "B", "C", "D")
DIAG_PAIRS = [
    ("lost", "found"),
    ("asked", "answered"),
    ("wanted", "got"),
    ("broke", "fixed"),
    ("hid", "found"),
]


def lexical(row):
    return {w for w in row if w[0].isalnum()}


def f1(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def step0_diagnostics(model):
    """Top-20 highest-kappa words and matched opening-vs-closing table."""
    top20 = {}
    for h in ("first", "active"):
        items = [
            (v, k, model.kappa_support[h].get(v, 0))
            for v, k in model.kappa_t1[h].items()
            if model.kappa_support[h].get(v, 0) >= 20
        ]
        items.sort(key=lambda x: x[1], reverse=True)
        top20[h] = [{"word": v, "kappa_t1": round(k, 5), "ctx": c} for v, k, c in items[:20]]

    pairs = []
    for opn, cls in DIAG_PAIRS:
        row = {"open": opn, "close": cls}
        for h in ("first", "active"):
            ko1 = model.kappa_t1[h].get(opn, 0.0)
            kc1 = model.kappa_t1[h].get(cls, 0.0)
            ko2 = model.kappa_t2[h].get(opn, 0.0)
            kc2 = model.kappa_t2[h].get(cls, 0.0)
            row[f"{h}_t1_open"] = round(ko1, 5)
            row[f"{h}_t1_close"] = round(kc1, 5)
            row[f"{h}_t1_diff"] = round(ko1 - kc1, 5)
            row[f"{h}_t2_diff"] = round(ko2 - kc2, 5)
        pairs.append(row)
    return {"top20": top20, "pairs": pairs, "scale": model.kappa_scale}


def step1_probes(model, cases):
    """(a) Unique-ID recurrence probe: kappa vs idf vs shuffled vs constant.
    (b) Teacher-forced bank ceiling: in top-256 vs truncated vs unseen."""
    rec_wins = {m: [] for m in ("kappa", "idf", "shuffled", "constant")}
    ceiling = {"in_top256": 0, "truncated": 0, "unseen": 0, "total": 0}

    for story, split in cases:
        prefix = [w for row in story[:split] for w in row]
        nxt = story[split]
        nxt_set = set(nxt)
        pref_content = {w for w in prefix[-WINDOW:] if is_content(model, w)}
        recurring = pref_content & nxt_set
        foils = pref_content - nxt_set

        # (a) Unique-ID recurrence probe
        if recurring and foils:
            for mode in ("kappa", "idf", "shuffled", "constant"):
                kmap = model.kappa_t1 if mode == "kappa" else model.kappa_shuffled
                h1 = head1_scores(
                    model, prefix, mode=mode, kappa_map=kmap, scale=model.kappa_scale
                )
                if h1 is None:
                    continue
                kept, _, _, _, raw_scores, _ = h1
                # Aggregate to unique word IDs (max score across occurrences of same word)
                w_score = {}
                for idx, (_, w, _, _) in enumerate(kept):
                    s = float(raw_scores[idx])
                    if w not in w_score or s > w_score[w]:
                        w_score[w] = s
                r_scores = [w_score[w] for w in recurring if w in w_score]
                f_scores = [w_score[w] for w in foils if w in w_score]
                if r_scores and f_scores:
                    # Pairwise AUC / win rate
                    wins = 0.0
                    tot = len(r_scores) * len(f_scores)
                    for rs in r_scores:
                        for fs in f_scores:
                            wins += 0.5 if abs(rs - fs) < 1e-12 else float(rs > fs)
                    rec_wins[mode].append(wins / tot)

        # (b) Teacher-forced bank ceiling at each gold recurring content word
        ctx = [START, START]
        for w in nxt:
            if w in recurring:
                key = tuple(ctx[-2:])
                used_key = key if key in model.banks else key[-1:]
                terms = model.banks[used_key][0]
                ceiling["total"] += 1
                if w in terms:
                    ceiling["in_top256"] += 1
                else:
                    c2 = model.full_counts.get(used_key)
                    if c2 is not None and w in c2:
                        ceiling["truncated"] += 1
                    else:
                        ceiling["unseen"] += 1
            ctx.append(w)

    tot = max(1, ceiling["total"])
    return {
        "recurrence_auc": {
            m: {"n": len(v), "win": float(np.mean(v)) if v else 0.5}
            for m, v in rec_wins.items()
        },
        "bank_ceiling": {
            "total": ceiling["total"],
            "in_top256_pct": round(100.0 * ceiling["in_top256"] / tot, 2),
            "truncated_pct": round(100.0 * ceiling["truncated"] / tot, 2),
            "unseen_pct": round(100.0 * ceiling["unseen"] / tot, 2),
        },
    }


def score_draft(draft, prefix, ref, foil, gate):
    out = lexical(draft.row)
    return dict(
        error=draft.error,
        length=len(draft.row),
        gate=gate,
        echo=f1(out, prefix),
        first8=f1(lexical(draft.row[:8]), ref),
        next=f1(out, ref),
        new=f1(out - prefix, ref - prefix),
        contrast=f1(out, ref) - f1(out, foil),
    )


def evaluate_factorial(model, cases):
    rng = np.random.default_rng(117)
    rows = []
    for story, split in cases:
        draws = rng.random((BUDGET, SPAN))
        context = story[:split]
        prefix = [w for row in context for w in row]
        turns = [model.observe(row) for row in context[-4:]]
        target = model.project(model.context(turns), np.arange(len(model.keys)))
        ref, foil = map(lexical, story[split : split + 2])
        rec = {}
        for v in VARIANTS:
            best, _, gate = model.run_factorial(turns, target, draws, prefix, variant=v)
            rec[v] = score_draft(best, lexical(prefix), ref, foil, gate)
        rows.append(rec)

    # Means + pre-registered contrasts with 2,000 story-level paired bootstrap samples
    b_rng = np.random.default_rng(42)
    idx = b_rng.integers(len(rows), size=(2000, len(rows)))

    means = {
        v: {k: float(np.mean([r[v][k] for r in rows])) for k in rows[0]["A"]}
        for v in VARIANTS
    }

    def boot(diff_arr):
        lo, hi = np.quantile(diff_arr[idx].mean(axis=1), [0.025, 0.975])
        return {"mean": float(diff_arr.mean()), "interval": [float(lo), float(hi)]}

    contrasts = {}
    for k in ("next", "first8", "new", "echo"):
        a = np.array([r["A"][k] for r in rows])
        b = np.array([r["B"][k] for r in rows])
        c = np.array([r["C"][k] for r in rows])
        d = np.array([r["D"][k] for r in rows])
        contrasts[k] = {
            "D_minus_A": boot(d - a),
            "B_minus_A": boot(b - a),
            "C_minus_A": boot(c - a),
            "D_minus_C": boot(d - c),
            "interaction": boot((d - c) - (b - a)),
        }
    return {"stories": len(rows), "means": means, "contrasts": contrasts}


def full_windows(stream):
    for text in stream:
        story = segments(text)
        length = 0
        for i, row in enumerate(story[:-2], 1):
            length += len(row)
            if length >= WINDOW:
                yield story, i
                break


def samples(model):
    lines = [
        "# Recursive sample (ex117e 2x2 factorial: A, B, C, D)",
        "",
        "Fixed inputs from example.txt. Each reply enters the next turn.",
        "",
    ]
    for v in VARIANTS:
        chat = KappaChat(model, variant=v)
        lines.extend([f"## Variant {v}", "", "~~~text"])
        for text in (ROOT / "example.txt").read_text().splitlines():
            if text == "/exit":
                break
            lines.append("> " + text)
            if text == "/reset":
                chat = KappaChat(model, variant=v)
                continue
            top_before = ", ".join(f"{w}:{p:.2f}" for w, p in chat.top_open(3))
            best, _, gate = chat.reply(text)
            if v != "A":
                lines.append(f"  [gate={gate:.2f} | open_before={top_before}]")
            lines.append("+ " + render(best.row))
        lines.extend(["~~~", ""])
    (ROOT / "SAMPLES.md").write_text("\n".join(lines))


def main():
    model, stream = load_model()
    samples(model)
    cases = list(islice((rows for s in stream if len(rows := segments(s)) >= 5), 512))
    opening_cases = [(s, 3) for s in cases]
    full_cases = list(islice(full_windows(stream), 512))

    s0 = step0_diagnostics(model)
    s1_open = step1_probes(model, opening_cases)
    s1_full = step1_probes(model, full_cases)
    s2_open = evaluate_factorial(model, opening_cases)
    s2_full = evaluate_factorial(model, full_cases)

    results = dict(
        pairs=len(model.keys),
        vocabulary=len(model.index) - 1,
        step0=s0,
        step1_opening=s1_open,
        step1_full_window=s1_full,
        step2_opening=s2_open,
        step2_full_window=s2_full,
    )
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("=== STEP 0: Top-10 kappa_t1 (first / active) ===")
    for h in ("first", "active"):
        print(f"  {h}:", [(x["word"], x["kappa_t1"]) for x in s0["top20"][h][:10]])
    print("=== STEP 0: Matched Opening vs Closing Pairs ===")
    for p in s0["pairs"]:
        print(
            f"  {p['open']:7s} vs {p['close']:8s} | "
            f"first t1={p['first_t1_diff']:+.5f} t2={p['first_t2_diff']:+.5f} | "
            f"active t1={p['active_t1_diff']:+.5f} t2={p['active_t2_diff']:+.5f}"
        )

    print("\n=== STEP 1: Probes ===")
    for label, s1 in (("opening", s1_open), ("full_window", s1_full)):
        print(f"  [{label}] ceiling={s1['bank_ceiling']}")
        for m, d in s1["recurrence_auc"].items():
            print(f"    {m:10s} n={d['n']} auc={d['win']:.4f}")

    print("\n=== STEP 2: 2x2 Factorial ===")
    for label, s2 in (("opening", s2_open), ("full_window", s2_full)):
        print(f"\n  [{label}]")
        for v in VARIANTS:
            m = s2["means"][v]
            print(
                f"    {v}: next={m['next']:.4f} first8={m['first8']:.4f} "
                f"new={m['new']:.4f} echo={m['echo']:.4f} gate={m['gate']:.3f}"
            )
        print("    Contrasts (next F1):")
        for cname, cd in s2["contrasts"]["next"].items():
            print(f"      {cname:12s}: {cd['mean']:+.4f} {cd['interval']}")


if __name__ == "__main__":
    main()
