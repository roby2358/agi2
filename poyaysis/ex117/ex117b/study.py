"""Paired evaluation of ex118a open-vs-closed state in ex117a's 6-step loop."""

import json
import os
from itertools import islice
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from open_loop import (
    BUDGET,
    SPAN,
    WINDOW,
    OpenClosedChat,
    load_model,
    open_closed_state,
    render,
    segments,
)

ROOT = Path(__file__).resolve().parent
MODES = ("baseline", "open_project", "open_steer", "open_full")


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
    raw_turns = context[-4:]
    turn_vecs = [model.observe(row) for row in raw_turns]
    ref, foil = map(lexical, story[split : split + 2])
    metrics = {}
    for mode in MODES:
        best, _ = model.run_mode(raw_turns, turn_vecs, draws, prefix, mode=mode)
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


def probe_counterfactual(model, cases):
    """Pre-generation discrimination: does the target prefer s_k over s_{k-1} (stalled_loop)
    and over s_{k+1} (wrong_phase_jump)?"""
    order = np.arange(len(model.keys))
    wins = {
        k: {"stalled_loop": [], "wrong_phase_jump": []}
        for k in ("baseline_proj", "open_proj", "open_direct")
    }
    for story, split in cases:
        raw_turns = story[max(0, split - 4) : split]
        turn_vecs = [model.observe(row) for row in raw_turns]
        v_prev = turn_vecs[-1]
        v_true = model.observe(story[split])
        v_jump = model.observe(story[split + 1])

        p_base = model.project(model.context(turn_vecs), order)
        o_perp = open_closed_state(model, raw_turns, turn_vecs)
        p_open = model.project_open(o_perp, order)

        for name, vec in [
            ("baseline_proj", p_base),
            ("open_proj", p_open),
            ("open_direct", o_perp),
        ]:
            s_true = float(vec @ v_true)
            s_prev = float(vec @ v_prev)
            s_jump = float(vec @ v_jump)
            wins[name]["stalled_loop"].append(
                0.5 if abs(s_true - s_prev) < 1e-10 else float(s_true > s_prev)
            )
            wins[name]["wrong_phase_jump"].append(
                0.5 if abs(s_true - s_jump) < 1e-10 else float(s_true > s_jump)
            )
    return {
        name: {task: float(np.mean(vals)) for task, vals in tasks.items()}
        for name, tasks in wins.items()
    }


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
        "# Recursive sample (baseline vs open_steer vs open_full)",
        "",
        "Fixed inputs from example.txt. Each reply enters the next turn.",
        "",
    ]
    for mode in ("baseline", "open_steer", "open_full"):
        chat = OpenClosedChat(model, mode=mode)
        lines.extend([f"## {mode}", "", "~~~text"])
        for text in (ROOT / "example.txt").read_text().splitlines():
            if text == "/exit":
                break
            lines.append("> " + text)
            if text == "/reset":
                chat = OpenClosedChat(model, mode=mode)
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
        probe_opening=probe_counterfactual(model, opening_cases),
        probe_full_window=probe_counterfactual(model, full_cases),
        opening=evaluate(model, opening_cases),
        full_window=evaluate(model, full_cases),
    )
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("=== Counterfactual Probes ===")
    for pkey in ("probe_opening", "probe_full_window"):
        print(pkey)
        for name, d in results[pkey].items():
            print(f"  {name:15s} stalled_loop={d['stalled_loop']:.4f}  wrong_phase_jump={d['wrong_phase_jump']:.4f}")

    print("\n=== Paired Generation ===")
    for group in ("opening", "full_window"):
        print(f"\n[{group}]")
        for name in MODES:
            st = results[group]["stats"][name]
            print(
                f"  {name:13s} next={st['next']['mean']:.4f} ({st['next']['minus_baseline']:+.4f} {st['next']['interval']}) "
                f"new={st['new']['mean']:.4f} ({st['new']['minus_baseline']:+.4f}) "
                f"first8={st['first8']['mean']:.4f} ({st['first8']['minus_baseline']:+.4f}) "
                f"echo={st['echo']['mean']:.4f}"
            )


if __name__ == "__main__":
    main()
