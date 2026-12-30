#!/usr/bin/env -S uv run --locked python
"""Interactive diagnostic REPL for ex117g: inspect when the predictive state
calls for prefix retrieval vs new content vs function/punctuation."""

import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX117E = Path(__file__).resolve().parent.parent / "ex117e"
EX117A = Path(__file__).resolve().parent.parent / "ex117a"
EX117 = Path(__file__).resolve().parent.parent
for p in (EX117E, EX117A, EX117):
    sys.path.insert(0, str(p))

from bridge import WINDOW
from dialogue import START, words
from kappa_loop import head1_scores, head2_id_boost, is_content, load_model

HELP = "Enter a turn to add to context, or '/probe <draft>' to inspect next-token signals. /reset /exit"


def inspect_slot(model, history, tokens, draft_words):
    turns = history[-4:]
    target = model.project(model.context(turns), np.arange(len(model.keys)))
    h1 = head1_scores(
        model, tokens, mode="kappa", kappa_map=model.kappa_t1, scale=model.kappa_scale
    )
    pref_content = {w for _, w, _, _ in h1[0]} if h1 is not None else set()

    ctx = [START, START] + draft_words
    key = tuple(ctx[-2:])
    used_key = key if key in model.banks else key[-1:]
    if used_key not in model.banks:
        print(f"+ Suffix {used_key} not in banks.")
        return
    terms, keys, bias, ids = model.banks[used_key]
    sp = model.stream.prediction((tokens + draft_words)[-WINDOW:])

    logits = keys @ (4 * target) + bias + 3 * (model.bridge.dest[ids] @ sp)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    entropy = float(-(probs * np.log(probs + 1e-12)).sum())
    cmask = np.array([is_content(model, w) for w in terms], dtype=bool)
    pmask = np.array([w in pref_content for w in terms], dtype=bool)
    base_content_p = float(probs[cmask].sum())
    base_prefix_p = float(probs[pmask].sum())
    _, gate_mass = head2_id_boost(h1, sp) if h1 is not None else ({}, 0.0)

    top_idx = np.argsort(probs)[::-1][:5]
    top_str = ", ".join(f"{terms[i]}:{probs[i]:.2f}" for i in top_idx)
    verdict = (
        "RETRIEVE"
        if (base_content_p >= 0.65 and base_prefix_p >= 0.08)
        else ("NEW_CONTENT" if base_content_p >= 0.65 else "FUNC/SYNTAX")
    )
    print(
        f"+ [{verdict:11s}] content_p={base_content_p:.3f} prefix_p={base_prefix_p:.3f} "
        f"ent={entropy:.2f} sink_gate={gate_mass:.2f} | top5: {top_str}"
    )


def main():
    model, _ = load_model()
    history, tokens = [], []
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/exit":
            break
        if line == "/reset":
            history, tokens = [], []
            print("+ Reset.")
        elif line == "/help":
            print("+", HELP)
        elif line.startswith("/probe"):
            draft = words(line[len("/probe") :].strip())
            if not history:
                print("+ Add at least one context line first.")
            else:
                inspect_slot(model, history, tokens, draft)
        elif line:
            w = words(line)
            tokens = (tokens + w)[-WINDOW:]
            history.append(model.observe(w))
            history = history[-4:]
            print(f"+ Added ({len(w)} tokens). Inspecting next-turn start:")
            inspect_slot(model, history, tokens, [])


if __name__ == "__main__":
    main()
