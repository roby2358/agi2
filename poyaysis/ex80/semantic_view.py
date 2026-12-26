"""Use the same saved probes in the workbench and the smaller REPLs."""

from ex80a import repl as checkpoint
from ex80b import repl as simulation

HELP = (
    "/descriptors CHAR|ROW  /effects  /writes  /persistence  "
    "/themes  /pairs  /alignment  /edits  /cues  /repeat  /ablate  /before  /moon"
)


def report(text):
    command, _, arg = text.partition(" ")
    if command == "/descriptors":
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
