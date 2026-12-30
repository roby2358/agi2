#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from kappa_loop import KappaChat, load_model, render

VARIANTS = ("A", "B", "C", "D")
HELP = "Enter any text, one turn per line. /mode <A|B|C|D> /trace /reset /exit"


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in VARIANTS else "D"
    model, _ = load_model()
    chat = KappaChat(model, variant=variant)
    trace = False
    print(f"+ [Variant {variant}] {HELP}")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/exit":
            break
        if line == "/reset":
            chat = KappaChat(model, variant=variant)
            print(f"+ Reset (Variant {variant}).")
        elif line == "/trace":
            trace = not trace
            print("+ Trace", "on" if trace else "off")
        elif line.startswith("/mode"):
            parts = line.split()
            if len(parts) == 2 and parts[1] in VARIANTS:
                variant = parts[1]
                chat = KappaChat(model, variant=variant)
                print(f"+ Variant set to {variant} (history reset).")
            else:
                print("+ Variants:", ", ".join(VARIANTS))
        elif line == "/help":
            print("+", HELP)
        elif line:
            top_before = ", ".join(f"{w}:{p:.2f}" for w, p in chat.top_open(3))
            best, drafts, gate = chat.reply(line)
            if trace:
                print(f"+ [gate={gate:.2f} | open_before={top_before}]")
                for d in drafts:
                    print(f"+ {d.error:.3f} {render(d.row)}")
            print("+", render(best.row))


if __name__ == "__main__":
    main()
