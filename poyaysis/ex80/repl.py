#!/usr/bin/env python3
"""Score fixed prompts of up to 64 characters, just as in our evaluation."""

from pathlib import Path
import os
import sys
import subprocess

here = Path(__file__).resolve().parent
os.chdir(here)
sys.path.insert(0, str(here / "build/deps"))
python = here.parents[1] / ".venv/bin/python"
if python.exists() and Path(sys.prefix) != python.parent.parent:
    os.execv(python, [str(python), *sys.argv])
from feedforward import HELP, report
import head_view
import semantic_view
HELP = semantic_view.HELP + "  " + head_view.HELP + "  " + HELP
from evaluate import read, ensemble, run, np
from refine import trace

vocab = read("../ex76/config")["vocab"]
codes = {c: i for i, c in enumerate(vocab)}


def show(label, p):
    print(
        "+",
        label.ljust(16),
        "  ".join(f"{vocab[i]!r} {p[i]:.2%}" for i in np.argsort(-p)[:3]),
    )


def predict(text, roles):
    if len(text) > 64:
        print("+ Use at most 64 characters.")
        return
    ids = np.zeros((1, 64), dtype=int)
    ids[0, : len(text)] = [codes.get(c, 1) for c in text]
    t = len(text) - 1
    ref = subprocess.check_output(["../ex76/build/daughter", "--check", text])
    show("Daughter", np.exp(np.frombuffer(ref, "<f8")[-384:]))
    show("Ex79 hard", trace(ids, [1, 1, 1])[2][t])
    if roles:
        from specialize import FIXED, ADAPTIVE

        for label, setting in (
            ("Only local vote", [256, 1, 1, 5]),
            ("Only broad vote", FIXED),
            ("Conditional", ADAPTIVE),
            ("All vote", [256, 1, 1, 15]),
        ):
            show(label, trace(ids, setting)[2][t])
    for name in (
        ("vote", "mixed", "adaptive", "channels") if roles else ("hard", "vote")
    ):
        d = trace(ids, read(name)["setting"])
        show(name + " rules", ensemble(name, d + (None,))[t])
    if roles:
        return
    for setting in ((7, 16), (24, 16777216)):
        show(f"numerical {setting[0]} bits", run(setting, ids[:, : t + 1])[t])


if __name__ == "__main__":
    roles = False
    print(
        "+ Enter a prompt starting with ~. /roles compares head policies, /original restores the original comparison, /quit exits."
    )
    print("+", HELP)
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text == "/quit":
            break
        if text.partition(" ")[0] in ("/recency", "/window", "/heads", "/addressing", "/values", "/factors", "/exceptions"):
            head_view.show(text)
            continue
        if semantic_view.report(text):
            continue
        if report(text):
            continue
        if text.startswith("/") and text not in ("/roles", "/original"):
            print("+ /roles  /original  /quit ", HELP)
            continue
        if text in ("/roles", "/original"):
            roles = text == "/roles"
            if roles and not all(
                Path(f"build/{name}.npz").exists()
                for name in ("mixed", "adaptive", "channels")
            ):
                print("+ Run just cc-revise first.")
                roles = False
            else:
                print("+ Head roles" if roles else "+ Original comparison")
        elif text:
            predict(text, roles)
