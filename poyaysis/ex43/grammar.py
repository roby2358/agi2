"""Infer a reversible linear construction from grounded spans."""

import itertools
from collections import Counter


def align(text, edge):
    words = text.split()
    options = []
    for name in edge:
        parts = name.split()
        options.append(
            [
                (i, i + len(parts), words[i + len(parts) - 1][len(parts[-1]) :])
                for i in range(len(words) - len(parts) + 1)
                if words[i : i + len(parts) - 1] == parts[:-1]
                and words[i + len(parts) - 1].startswith(parts[-1])
            ]
        )
    for spans in itertools.product(*options):
        cursor = 0
        template = []
        for start, stop, j in sorted((a, b, j) for j, (a, b, _) in enumerate(spans)):
            if start < cursor:
                break
            template.extend(words[cursor:start])
            template.append((j, spans[j][2]))
            cursor = stop
        else:
            yield tuple(template + words[cursor:])


def induce(pairs):
    counts = Counter()
    for text, edge in pairs:
        forms = set(align(text, edge))
        if len(forms) == 1:
            counts.update(forms)
    return [list(t) for t, n in counts.most_common() if n >= 3]


def render(form, edge):
    return " ".join(x if isinstance(x, str) else edge[x[0]] + x[1] for x in form)


def readings(form, text):
    words = text.split()

    def visit(i, j, values):
        if i == len(form):
            if j == len(words):
                yield tuple(values)
            return
        token = form[i]
        if isinstance(token, str):
            if j < len(words) and words[j] == token:
                yield from visit(i + 1, j + 1, values)
            return
        field, suffix = token
        for end in range(j + 1, len(words) - (len(form) - i - 1) + 1):
            if not words[end - 1].endswith(suffix) or len(words[end - 1]) <= len(
                suffix
            ):
                continue
            new = values.copy()
            new[field] = " ".join(words[j:end]).removesuffix(suffix)
            yield from visit(i + 1, end, new)

    yield from visit(0, 0, [None] * 3)


def parse(forms, text, verbs):
    return {e for form in forms for e in readings(form, text) if e[1] in verbs}
