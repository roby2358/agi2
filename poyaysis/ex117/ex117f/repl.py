#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from ablation_loop import MODES, AblationChat, load_model, render

HELP = "Enter any text, one turn per line. /mode <name> /trace /reset /exit"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in MODES else "D_kappa_syn"
    model, _ = load_model()
    chat = AblationChat(model, mode=mode)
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
            chat = AblationChat(model, mode=mode)
            print(f"+ Reset ({mode}).")
        elif line == "/trace":
            trace = not trace
            print("+ Trace", "on" if trace else "off")
        elif line.startswith("/mode"):
            parts = line.split()
            if len(parts) == 2 and parts[1] in MODES:
                mode = parts[1]
                chat = AblationChat(model, mode=mode)
                print(f"+ Mode set to {mode} (history reset).")
            else:
                print("+ Modes:", ", ".join(MODES))
        elif line == "/help":
            print("+", HELP)
        elif line:
            best, drafts, gate = chat.reply(line)
            if trace:
                print(f"+ [gate={gate:.2f}]")
                for d in drafts:
                    print(f"+ {d.error:.3f} {render(d.row)}")
            print("+", render(best.row))


if __name__ == "__main__":
    main()
