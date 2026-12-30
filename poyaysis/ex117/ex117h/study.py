"""Paired 6-mode evaluation for ex117h (A, D, H1, H2, H3, H4) with fluency diagnostics."""

import json
import os
from itertools import islice
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from gated_loop import (
    BUDGET,
    MODES,
    SPAN,
    WINDOW,
    GatedChat,
    load_model,
    render,
    segments,
)

ROOT = Path(__file__).resolve().parent


def lexical(row):
    return {w for w in row if w[0].isalnum()}


def f1(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def score_draft(model, draft, prefix, ref, foil, gate):
    out = lexical(draft.row)
    all_lp, func_lp, unseen_rate = model.transition_fluency(draft.row)
    return dict(
        error=draft.error,
        length=len(draft.row),
        gate=gate,
        echo=f1(out, prefix),
        first8=f1(lexical(draft.row[:8]), ref),
        next=f1(out, ref),
        new=f1(out - prefix, ref - prefix),
        fluency_all=all_lp,
        fluency_func=func_lp,
        unseen_2tok=unseen_rate,
    )


def evaluate(model, cases):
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
        for m in MODES:
            best, _, gate = model.run_gated(turns, target, draws, prefix, mode=m)
            rec[m] = score_draft(model, best, lexical(prefix), ref, foil, gate)
        rows.append(rec)

    b_rng = np.random.default_rng(42)
    idx = b_rng.integers(len(rows), size=(2000, len(rows)))

    means = {
        m: {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0]["A"]}
        for m in MODES
    }

    def boot(diff_arr):
        lo, hi = np.quantile(diff_arr[idx].mean(axis=1), [0.025, 0.975])
        return {"mean": float(diff_arr.mean()), "interval": [float(lo), float(hi)]}

    contrasts = {}
    for k in ("next", "first8", "new", "echo", "fluency_all", "unseen_2tok"):
        vals = {m: np.array([r[m][k] for r in rows]) for m in MODES}
        contrasts[k] = {
            f"{m}_minus_A": boot(vals[m] - vals["A"]) for m in MODES[1:]
        }
        for m in ("H1", "H2", "H3", "H4"):
            contrasts[k][f"{m}_minus_D"] = boot(vals[m] - vals["D"])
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
        "# Recursive sample (ex117h: A vs D vs H2 vs H4)",
        "",
        "Fixed inputs from example.txt. Each reply enters the next turn.",
        "",
    ]
    for mode in ("A", "D", "H2", "H4"):
        chat = GatedChat(model, mode=mode)
        lines.extend([f"## {mode}", "", "~~~text"])
        for text in (ROOT / "example.txt").read_text().splitlines():
            if text == "/exit":
                break
            lines.append("> " + text)
            if text == "/reset":
                chat = GatedChat(model, mode=mode)
                continue
            best, _, gate = chat.reply(text)
            if mode != "A":
                lines.append(f"  [gate={gate:.2f}]")
            lines.append("+ " + render(best.row))
        lines.extend(["~~~", ""])
    (ROOT / "SAMPLES.md").write_text("\n".join(lines))


def main():
    model, stream = load_model()
    samples(model)
    cases = list(islice((rows for s in stream if len(rows := segments(s)) >= 5), 512))
    opening_cases = [(s, 3) for s in cases]
    full_cases = list(islice(full_windows(stream), 512))

    res_open = evaluate(model, opening_cases)
    res_full = evaluate(model, full_cases)
    results = dict(opening=res_open, full_window=res_full)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    for label, res in (("opening", res_open), ("full_window", res_full)):
        print(f"\n=== [{label}] ===")
        for m in MODES:
            d = res["means"][m]
            print(
                f"  {m:4s} next={d['next']:.4f} f8={d['first8']:.4f} new={d['new']:.4f} "
                f"echo={d['echo']:.4f} lp={d['fluency_all']:.2f} flp={d['fluency_func']:.2f} "
                f"unseen={d['unseen_2tok']:.3f} gate={d['gate']:.3f}"
            )
        print("  Contrasts (next F1 vs A):")
        for m in MODES[1:]:
            cd = res["contrasts"]["next"][f"{m}_minus_A"]
            print(f"    {m:4s} - A : {cd['mean']:+.4f} {cd['interval']}")


if __name__ == "__main__":
    main()
