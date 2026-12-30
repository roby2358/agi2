#!/usr/bin/env -S uv run --locked python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from dialogue import Chat, load, render

HELP = "Enter any text, one turn per line. /trace /reset /exit"


def main():
    model, _ = load(True)
    chat = Chat(model)
    trace = False
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/exit":
            break
        if line == "/reset":
            chat = Chat(model)
            print("+ Reset.")
        elif line == "/trace":
            trace = not trace
            print("+ Trace", "on" if trace else "off")
        elif line == "/help":
            print("+", HELP)
        elif line:
            best, drafts = chat.reply(line)
            if trace:
                for d in drafts:
                    print(f"+ {d.error:.3f} {render(d.row)}")
            print("+", render(best.row))


if __name__ == "__main__":
    main()
