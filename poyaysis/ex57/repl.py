#!/usr/bin/env python3
"""Inspect the fitted quotient and its limits."""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    python = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

from experiment import ACTIONS, ISSUES, ROLES, fit, predict, project, run, world

HELP = """Type a hospital participant to see its role, e.g. chief physician 1.
/roles lists the hospital map. /actions shows the induced operators.
/issues NAME predicts a target class. /remove shows what losing belongs costs.
/damage K changes K hidden targets to wards (0 to 5). /quit exits."""


def main():
    _, rules, _, abstract, labels = fit()
    test, names, _ = world("hospital", 5, 62)
    mapping = project(test[:ISSUES], rules)
    roles = [ROLES[labels[i]] for i in mapping.argmax(axis=0)]
    prediction = predict(mapping, abstract)
    results = run()
    print("+", HELP)
    try:
        while True:
            line = input("> ").strip().lower()
            if not sys.stdin.isatty():
                print(line)
            cmd, _, arg = line.partition(" ")
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/roles":
                for name, role in sorted(zip(names, roles)):
                    print(f"+ {name} → {role}")
            elif cmd == "/actions":
                for verb, op in zip(ACTIONS, abstract):
                    for dst, src in zip(*op.nonzero()):
                        print(f"+ {ROLES[labels[src]]} {verb} {ROLES[labels[dst]]}")
            elif cmd == "/damage" and arg in ("0", "1", "2", "3", "4", "5"):
                row = results["damage"][int(arg)]
                print(
                    f"+ {row['right']}/5 target classes correct · squared residual {row['residual_squared']}"
                )
            elif cmd == "/remove":
                row = results["without_belongs"]
                print(
                    f"+ Rank {row['rank']} · residual {row['residual']} · {row['candidates']} possible targets across {', '.join(row['roles'])}"
                )
            elif cmd == "/issues" and arg in names:
                target = prediction[:, list(names).index(arg)]
                if not target.any():
                    print("+ No outgoing issues edge predicted.")
                    continue
                role = ROLES[labels[target.argmax()]]
                possible = sorted(name for name, r in zip(names, roles) if r == role)
                print(
                    f"+ Predicted role: {role}. Compatible individuals: {', '.join(possible)}."
                )
            elif line in names:
                print("+", roles[list(names).index(line)])
            else:
                print("+", HELP)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
