#!/usr/bin/env -S uv run --locked python
import sys
import numpy as np
from heads import BANDS, ROOT, WIDTHS, correspondence, scores, generate


def chat(root):
    path = root / "heads.npz"
    if not path.exists():
        sys.exit("Run just cc-run in this directory first.")
    model = np.load(path)
    if "bands" not in model or not np.array_equal(model["bands"], BANDS):
        sys.exit("Head ranges changed. Run just cc-run in this directory to rebuild.")
    terms = model["terms"]
    ids = {w: i for i, w in enumerate(terms)}
    width = 256
    h = scores(model[f"e{width}"], model[f"w{width}"])
    print("+ Four ordered heads · 256 dimensions · /help")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not line:
            continue
        parts = line.split()
        if line == "/exit":
            break
        if line == "/help":
            print(
                "+ Enter words separated by spaces. /width 64|128|256, /neighbors WORD, /vocabulary, /exit"
            )
            print(
                "+ Cosines compare call and answer by word distance. Max keeps the strongest vote per vocabulary word. Mean averages votes."
            )
            continue
        if line == "/vocabulary":
            print("+", " ".join(sorted(terms[1:])))
            continue
        if parts[0] == "/width":
            if len(parts) == 2 and parts[1] in list(map(str, WIDTHS)):
                width = int(parts[1])
                h = scores(model[f"e{width}"], model[f"w{width}"])
            print("+ Width", width)
            continue
        if parts[0] == "/neighbors":
            if len(parts) != 2 or parts[1] not in ids:
                print("+ Supply one vocabulary word.")
                continue
            e = model[f"e{width}"]
            u = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-12)
            print("+", *terms[np.argsort(-(u @ u[ids[parts[1]]]))[1:11]])
            continue
        if line.startswith("/"):
            print("+ Try /help.")
            continue
        prompt = [ids.get(w, 0) for w in parts[-64:]]
        if 0 in prompt:
            print("+ Unknown words occupy <unk> positions.")
        for label, group in [("next", h[:1]), ("all ", h)]:
            answer = generate(group, prompt, 12, 106)
            print("+", label, *terms[answer])
            for name, pool in (("max ", np.max), ("mean", np.mean)):
                values = correspondence(h, prompt, answer, pool)
                columns = []
                for (lo, hi), value in zip(BANDS, values):
                    band = str(lo) if lo == hi else f"{lo}–{hi}"
                    columns.append(f"{band}={value:.4f}")
                print(f"+   {name} cos(T(call), T(answer))  " + "  ".join(columns))


if __name__ == "__main__":
    chat(ROOT)
