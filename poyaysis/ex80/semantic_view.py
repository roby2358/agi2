"""Use the same saved probes in the workbench and the smaller REPLs."""

import pointer_view
from ex80a import repl as checkpoint
from ex80b import repl as simulation

from ex80c import repl as correction

HELP = (
    "/copy24 ~PROMPT  /axis N [~PROMPT]  /probe NAME  /loops  "
    "/steer PROMPT [TARGET]  /daughter  /tang  /switches  /streaks  "
    "/descriptors CHAR|ROW  /effects  /writes  /persistence  "
    "/themes  /pairs  /alignment  /edits  /cues  /repeat  /ablate  /before  /moon"
)


def report(text):
    command, _, arg = text.partition(" ")
    if pointer_view.report(command, arg):
        return True
    if command == "/steer":
        from steering import show

        show(arg)
    elif command in {"/daughter", "/tang", "/switches", "/streaks"}:
        correction.show_command(command[1:])
    elif command == "/descriptors":
        if not arg:
            print("+ Try /descriptors 琴 or /descriptors 26")
        else:
            checkpoint.show_command("/groups " + arg)
    elif command in {"/effects", "/writes", "/persistence"}:
        checkpoint.show_command(command)
    elif command in set(simulation.SECTIONS) | {
        "/pairs",
        "/alignment",
        "/ablate",
        "/before",
        "/moon",
    }:
        print(
            "+ Same clause / next clause. Positive exclusion means loss of rival mass."
        )
        simulation.show_command(command)
    else:
        return False
    return True
