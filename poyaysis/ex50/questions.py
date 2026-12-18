"""Generate observable alternatives for live role ties and clause attachments."""

from ex49.ask import gain
from ex46.compose import clause


def split(features):
    # Ask about membership in a recorded group. Missing evidence stays unknown.
    best = None
    score = 0
    for key in sorted(set().union(*features.values())):
        group = {name for name, row in features.items() if key in row}
        bits = gain([name in group for name in features])
        if bits > score:
            best = (key, group, bits)
            score = bits
    return best


def attachments(model, joins, text):
    # A who B and C can coordinate C with either the main or relative clause.
    if text.split().count("who") != 1 or text.split().count("and") != 1:
        return set()
    main, _, rest = text.partition(" who ")
    relative, _, tail = rest.partition(" and ")
    if not all(0 < len(s.split()) <= 10 for s in (main, relative, tail)):
        return set()
    return {
        (a, b, c)
        for a, x in clause(model, main)
        for b, y in clause(model, relative, x[joins["who"]])
        for subject in (x[joins["and"]], y[joins["and"]])
        for c, _ in clause(model, tail, subject)
    }
