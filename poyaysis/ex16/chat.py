import re
import sys
from contest import expedition, report, rank


def replies(lines):
    c = expedition()
    pending = None
    for t, line in enumerate(lines, 1):
        text = line.strip().lower().removeprefix("expedition | ").rstrip("?.")
        if not text:
            continue
        if text == "/reset":
            c = expedition()
            pending = None
            yield "Reset."
            continue
        if text == "/undo":
            if c.ledger:
                c.update(max(c.ledger))
            pending = None
        elif text in ("what would change your mind", "/ask"):
            options = c.questions()
            if not options:
                yield "No unasked questions."
                continue
            pending = options[0][2]
            a, v, b = pending
            yield f"Does the {a} {v[:-1]} the {b}?"
            continue
        elif pending and text in ("yes", "no", "unknown", "i don't know"):
            if text in ("yes", "no"):
                c.update(t, pending, 1 if text == "yes" else -1)
            else:
                c.skipped.add(pending)
            pending = None
        elif m := re.fullmatch(
            r"(?:a |the )?(captain|scientist) (does not )?(directs?|appoints?|commands?) (?:an? |the )?(expedition|coordinator|watch)",
            text,
        ):
            e = m[1], m[3].rstrip("s") + "s", m[4]
            if e not in c.index:
                yield "Outside the three diagnostic duties."
                continue
            c.update(t, e, -1 if m[2] else 1)
            pending = None
        elif text.startswith("why") or text == "/evidence":
            for name, (_, _, i) in rank(c.rows):
                if text not in ("why", "/evidence") and name not in text:
                    continue
                for e, w in c.maps[i][-1]:
                    refs = [k for k, (x, _) in c.ledger.items() if x == e]
                    state = {
                        1: "supported",
                        -1: "denied",
                        0: "disputed",
                        None: "unknown",
                    }[c.facts().get(e)]
                    yield f"{' '.join(e)} — {state}, weight {w}, turns {refs}"
            continue
        elif text not in (
            "/contenders",
            "who in an expedition is like a king",
            "who in the expedition is like a king",
        ):
            yield "Try /contenders, /evidence, /ask, yes, no, unknown, /undo or /reset. Example: A captain appoints a coordinator."
            continue
        yield report(c)


def chat():
    print(
        "+ Expedition trial. The king rules a kingdom, appoints a governor and commands a guard. Type /help."
    )

    def read():
        for line in sys.stdin:
            if not sys.stdin.isatty():
                print(">", line.strip())
            yield line
            if sys.stdin.isatty():
                print("> ", end="", flush=True)

    if sys.stdin.isatty():
        print("> ", end="", flush=True)
    for reply in replies(read()):
        print("+", reply)
