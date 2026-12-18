"""Replay ex48 attention on the active fragment of the ex04 lexicon."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ex48.discover import load, apply, select

RULES, HEADS = load()
SYMBOLS = ["S", "NP", "PP", "/", "\\"]


def vocabulary():
    forms = {}
    for line in (ROOT / "ex04/lexicon.ccg").read_text().splitlines():
        if line.startswith("# --- Relational prepositions"):
            break
        fields = line.split()
        if "voice=active" not in fields or fields[1] not in (
            r"(S\NP)/NP",
            r"(S\NP)/PP",
        ):
            continue
        lemma = next(s[6:] for s in fields if s.startswith("lemma="))
        forms[fields[0]] = (lemma, fields[1].split("/")[-1])
    return forms


FORMS = vocabulary()


def encode(tree):
    x = np.zeros((7, len(SYMBOLS)))

    def fill(i, t):
        symbol = t if isinstance(t, str) else t[0]
        x[i, SYMBOLS.index(symbol)] = 1
        if isinstance(t, list):
            fill(2 * i + 1, t[1])
            fill(2 * i + 2, t[2])

    fill(0, tree)
    return x


def decode(x, i=0):
    row = x[i].round()
    if row.sum() != 1:
        raise ValueError("Invalid compiled category.")
    symbol = SYMBOLS[row.argmax()]
    if symbol in ["/", "\\"]:
        return [symbol, decode(x, 2 * i + 1), decode(x, 2 * i + 2)]
    return symbol


def show(t):
    if isinstance(t, str):
        return t
    return f"({show(t[1])}{t[0]}{show(t[2])})"


def parse(sentence):
    words = sentence.lower().rstrip(".").split()
    if (
        len(words) not in (3, 4)
        or words[1] not in FORMS
        or not all(w.isalpha() for w in words)
    ):
        raise ValueError(
            "Try /ccg Ishmael knows Starbuck or /ccg Ishmael reports to Starbuck."
        )
    rel, arg = FORMS[words[1]]
    if (arg == "PP" and words[2:-1] != ["to"]) or (arg == "NP" and len(words) != 3):
        raise ValueError("The complement does not match this verb.")
    nodes = [
        ("NP", words[0]),
        (["/", ["\\", "S", "NP"], arg], lambda obj: lambda subj: (subj, rel, obj)),
    ]
    if arg == "PP":
        nodes.append((["/", "PP", "NP"], lambda x: x))
    nodes.append(("NP", words[-1]))
    steps = []
    while len(nodes) > 1:
        for k, ((l, a), (r, b)) in enumerate(zip(nodes, nodes[1:])):
            i = select(RULES, l, r)
            if i is None:
                continue
            t = decode(apply(HEADS, i, encode(l), encode(r)))
            if isinstance(RULES[i][0], int):
                name, value = "backward application", b(a)
            elif isinstance(RULES[i][1], int):
                name, value = "forward application", a(b)
            else:
                name, value = "forward composition", lambda x, f=a, g=b: f(g(x))
            steps.append(f"{name} · {show(l)} + {show(r)} → {show(t)}")
            nodes[k : k + 2] = [(t, value)]
            break
        else:
            raise ValueError("No licensed reduction.")
    return nodes[0][1], steps
