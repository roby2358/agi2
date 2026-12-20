"""Session-local clarifications. Never write a preference to the fact store."""

from ex49.ask import DATA, ALL, LABELS, choose, prompt, view
from ex50.questions import split, attachments
from constructions import MODEL, JOINS


def missing_duties(source, candidates):
    observed = set().union(*(row.keys() for row in candidates.values()))
    if not all(source.keys() & row.keys() for row in candidates.values()):
        return []
    return [
        key
        for key in sorted(source.keys() - observed)
        if not key.startswith("receives ") and "→" not in key
    ]


class Choice:
    def __init__(self, kind, items, source=None):
        self.source = source or {}
        self.kind = kind
        self.items = items
        self.history = []

    def question(self):
        if len(self.items) == 1:
            return None
        if self.kind == "role":
            result = split(self.items)
            if not result:
                duties = missing_duties(self.source, self.items)
                if not duties:
                    return None
                duty = " ".join(self.source[duties[0]]).strip()
                return (
                    f"Source duty · {duty}. Which role, if any, would you associate with that duty? Selection only.",
                    {name: name for name in self.items},
                )
            key, group, _ = result
            return (
                f"Do you mean a role in the recorded “{key}” group ({', '.join(sorted(group))})?",
                {x: "yes" if x in group else "no" for x in self.items},
            )
        if self.kind == "reading":
            edges = {i: graph[-1] for i, graph in self.items.items()}
            if len({e[1:] for e in edges.values()}) == 1:
                _, v, b = next(iter(edges.values()))
                return f"Who {v}s {b}?", {i: e[0] for i, e in edges.items()}
            if len({e[:2] for e in edges.values()}) == 1:
                a, v, _ = next(iter(edges.values()))
                return f"Whom does {a} {v}?", {i: e[2] for i, e in edges.items()}
            return "Which reading?", {i: str(i) for i in self.items}
        q = choose(DATA["probes"], tuple(self.items), [1, 2])
        if not q:
            return None
        probe, field = q
        return prompt(probe, field), {
            i: view(probe["predictions"][i], field).lower() for i in self.items
        }

    def describe(self):
        if self.kind == "role":
            return ", ".join(self.items)
        if self.kind == "reading":
            return "\n".join(
                f"{i}. " + ", ".join(f"{a} {v}s {b}" for a, v, b in graph)
                for i, graph in self.items.items()
            )
        return ", ".join(self.items.values())

    def ask(self):
        if len(self.items) == 1:
            return "Selected " + self.kind + " · " + self.describe()
        q = self.question()
        if not q:
            return "No recorded feature separates these roles. Teach another duty with world | sentence."
        title, answers = q
        return (
            title
            + "  /answer "
            + " or ".join(sorted(set(answers.values())))
            + " or unknown"
        )

    def answer(self, value):
        q = self.question()
        if not q:
            return self.ask()
        title, answers = q
        if value == "unknown":
            return "Kept all remaining options. " + self.ask()
        keep = {i: x for i, x in self.items.items() if answers[i] == value}
        if not keep:
            return "Unrecognized answer. " + self.ask()
        self.history.append(title + " " + value)
        self.items = keep
        return self.ask()


def reading(text):
    graphs = sorted(attachments(MODEL, JOINS, text))
    if graphs:
        return Choice("reading", dict(enumerate(graphs, 1)))


def demo():
    return Choice("interpretation", {i: LABELS[i] for i in ALL})
