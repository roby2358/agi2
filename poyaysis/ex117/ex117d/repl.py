#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from open_heads import OpenHeadChat, load_model, render

MODES = ("baseline", "open_head_ungated", "open_head_gated", "open_head_sharp")
HELP = "Enter any text, one turn per line. /mode <name> /trace /reset /exit"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in MODES else "open_head_gated"
    model, _ = load_model()
    chat = OpenHeadChat(model, mode=mode)
    trace = False
    print(f"+ [{mode}] {HELP}")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/exit":
            break
        if line == "/reset":
            chat = OpenHeadChat(model, mode=mode)
            print(f"+ Reset ({mode}).")
        elif line == "/trace":
            trace = not trace
            print("+ Trace", "on" if trace else "off")
        elif line.startswith("/mode"):
            parts = line.split()
            if len(parts) == 2 and parts[1] in MODES:
                mode = parts[1]
                chat = OpenHeadChat(model, mode=mode)
                print(f"+ Mode set to {mode} (history reset).")
            else:
                print("+ Modes:", ", ".join(MODES))
        elif line == "/help":
            print("+", HELP)
        elif line:
            best, drafts, gate = chat.reply(line)
            if trace:
                top = ", ".join(f"{w}:{p:.2f}" for w, p in chat.top_open(3))
                print(f"+ [gate={gate:.2f} | open={top}]")
                for d in drafts:
                    print(f"+ {d.error:.3f} {render(d.row)}")
            print("+", render(best.row))


if __name__ == "__main__":
    main()
