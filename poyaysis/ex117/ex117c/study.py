"""Paired evaluation of passage-level 2nd-order binding B(H) in ex117a's loop."""

import json
import os
from itertools import islice
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from binding_loop import (
    BUDGET,
    SPAN,
    WINDOW,
    BindingChat,
    build_binding_matrix,
    load_model,
    query_binding,
    render,
    segments,
)

ROOT = Path(__file__).resolve().parent
MODES = ("baseline", "bind_dir", "bind_sym", "bind_strong")


def lexical(row):
    return {w for w in row if w[0].isalnum()}


def f1(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def score(draft, prefix, ref, foil):
    out = lexical(draft.row)
    return dict(
        error=draft.error,
        length=len(draft.row),
        echo=f1(out, prefix),
        new8=f1(lexical(draft.row[:8]) - prefix, ref - prefix),
        first8=f1(lexical(draft.row[:8]), ref),
        next=f1(out, ref),
        new=f1(out - prefix, ref - prefix),
        contrast=f1(out, ref) - f1(out, foil),
    )


def paired(model, story, split, draws):
    context = story[:split]
    prefix = [w for row in context for w in row]
    turns = [model.observe(row) for row in context[-4:]]
    target = model.project(model.context(turns), np.arange(len(model.keys)))
    ref, foil = map(lexical, story[split : split + 2])
    metrics = {}
    for mode in MODES:
        best, _ = model.run_bound(turns, target, draws, prefix, mode=mode)
        metrics[mode] = score(best, lexical(prefix), ref, foil)
    return metrics


def summary(rows):
    stats = {}
    rng = np.random.default_rng(42)
    indices = rng.integers(len(rows), size=(2000, len(rows)))
    for name in MODES:
        stats[name] = {}
        for key in rows[0][name]:
            x = np.array([r[name][key] for r in rows])
            delta = x - np.array([r["baseline"][key] for r in rows])
            lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            stats[name][key] = dict(
                mean=float(x.mean()),
                minus_baseline=float(delta.mean()),
                interval=[float(lo), float(hi)],
            )
    return stats


def evaluate(model, cases):
    rng = np.random.default_rng(117)
    rows = [paired(model, s, i, rng.random((BUDGET, SPAN))) for s, i in cases]
    return dict(stories=len(rows), stats=summary(rows))


def probe_binding_recall(model, cases):
    """Diagnostic: on held-out next segments, when a content word from the prefix
    recurs in the next segment (vs. a prefix content word that does NOT recur),
    does querying B(H) with the preceding 3 tokens rank the recurring word higher?"""
    wins_dir, wins_sym = [], []
    for story, split in cases:
        prefix = [w for row in story[:split] for w in row]
        nxt = story[split]
        B = build_binding_matrix(model, prefix)
        pref_content = {
            w for w in prefix[-WINDOW:] if w.isalpha() and w in model.index and model.idf[model.index[w]] > 3.0
        }
        nxt_set = set(nxt)
        foils = sorted(pref_content - nxt_set)
        if not foils:
            continue
        foil_ids = [model.index[w] for w in foils]
        foil_embs = model.embedding[foil_ids]
        for i, w in enumerate(nxt):
            if w in pref_content:
                recent = (prefix + nxt[:i])[-3:]
                w_emb = model.embedding[model.index[w]]
                for sym, bucket in ((False, wins_dir), (True, wins_sym)):
                    b = query_binding(model, B, recent, symmetric=sym)
                    s_true = float(w_emb @ b)
                    s_foil = float((foil_embs @ b).mean())
                    bucket.append(0.5 if abs(s_true - s_foil) < 1e-10 else float(s_true > s_foil))
    return dict(
        n=len(wins_dir),
        bind_dir_win=float(np.mean(wins_dir)) if wins_dir else 0.5,
        bind_sym_win=float(np.mean(wins_sym)) if wins_sym else 0.5,
    )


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
        "# Recursive sample (baseline vs bind_dir vs bind_sym vs bind_strong)",
        "",
        "Fixed inputs from example.txt. Each reply enters the next turn.",
        "",
    ]
    for mode in MODES:
        chat = BindingChat(model, mode=mode)
        lines.extend([f"## {mode}", "", "~~~text"])
        for text in (ROOT / "example.txt").read_text().splitlines():
            if text == "/exit":
                break
            lines.append("> " + text)
            if text == "/reset":
                chat = BindingChat(model, mode=mode)
                continue
            best, _ = chat.reply(text)
            lines.append("+ " + render(best.row))
        lines.extend(["~~~", ""])
    (ROOT / "SAMPLES.md").write_text("\n".join(lines))


def main():
    model, stream = load_model()
    samples(model)
    cases = list(islice((rows for s in stream if len(rows := segments(s)) >= 5), 512))
    opening_cases = [(s, 3) for s in cases]
    full_cases = list(islice(full_windows(stream), 512))

    results = dict(
        pairs=len(model.keys),
        vocabulary=len(model.index) - 1,
        probe_opening=probe_binding_recall(model, opening_cases),
        probe_full_window=probe_binding_recall(model, full_cases),
        opening=evaluate(model, opening_cases),
        full_window=evaluate(model, full_cases),
    )
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("=== Binding Recall Probe ===")
    for pkey in ("probe_opening", "probe_full_window"):
        d = results[pkey]
        print(f"  {pkey:18s} n={d['n']}  bind_dir={d['bind_dir_win']:.4f}  bind_sym={d['bind_sym_win']:.4f}")

    print("\n=== Paired Generation ===")
    for group in ("opening", "full_window"):
        print(f"\n[{group}]")
        for name in MODES:
            st = results[group]["stats"][name]
            print(
                f"  {name:12s} next={st['next']['mean']:.4f} ({st['next']['minus_baseline']:+.4f} {st['next']['interval']}) "
                f"new={st['new']['mean']:.4f} ({st['new']['minus_baseline']:+.4f}) "
                f"first8={st['first8']['mean']:.4f} ({st['first8']['minus_baseline']:+.4f}) "
                f"echo={st['echo']['mean']:.4f}"
            )


if __name__ == "__main__":
    main()
