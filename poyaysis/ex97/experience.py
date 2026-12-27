"""Compile a sparse successor vote and read a witness from a BPE prompt."""

from collections import Counter
import numpy as np
from corpus import encode, NL, V
from roles import lines, select, WITNESS

SENSES = ("heard", "saw")


def sensory_ids(tok):
    groups = ("sound song music voice heard", "light sight face shape saw")
    ids = [[tok.encode(word).ids for word in group.split()] for group in groups]
    if any(len(row) != 1 for group in ids for row in group):
        raise ValueError("Sensory cues must be single BPE tokens")
    return [[row[0] for row in group] for group in ids]


def corpus_examples(tok, poems):
    cues = sensory_ids(tok)
    index = {t: e for e, group in enumerate(cues) for t in group}
    for poem in poems:
        for line in poem.splitlines():
            ids = encode(tok, line)[1:]
            matches = [(i, index[t]) for i, t in enumerate(ids) if t in index]
            if len({e for i, e in matches}) == 1:
                i, e = matches[0]
                if i + 1 < len(ids):
                    yield e, ids[i:]


def compile_votes(examples):
    # Balanced event prior. One pooled pseudo-observation per local cue
    # shrinks rare conditional frequencies toward P(d|h).
    rows = [Counter(), Counter()]
    totals = [Counter(), Counter()]
    counts = [0, 0]
    for e, ids in examples:
        counts[e] += 1
        rows[e].update(zip(ids, ids[1:]))
        totals[e].update(ids[:-1])
    votes = {}
    for h, d in sorted(rows[0].keys() | rows[1].keys()):
        n = np.array([t[h] for t in totals])
        if not n.min():
            continue
        hits = np.array([r[h, d] for r in rows])
        prior = hits.sum() / n.sum()
        p = (hits + prior) / (n + 1)
        votes.setdefault(h, []).append((d, np.log(p / p.mean())))
    result = {}
    for h, items in votes.items():
        tokens, weights = zip(*items)
        result[h] = np.asarray(tokens), np.stack(weights).T
    return result, counts


def compile_experience(tok, poems):
    table, _ = compile_votes(corpus_examples(tok, poems))
    sizes = np.zeros(V, dtype=np.int64)
    for h, (tokens, _) in table.items():
        sizes[h] = len(tokens)
    return dict(
        event_ptr=np.r_[0, sizes.cumsum()],
        event_tokens=np.concatenate([table[h][0] for h in sorted(table)]),
        event_votes=np.concatenate([table[h][1] for h in sorted(table)], axis=1),
        event_verbs=np.array([group[-1] for group in sensory_ids(tok)]),
        event_article=np.array(encode(tok, "the")[1]),
        event_query=np.array(encode(tok, "remembers")[1:]),
    )


def witness(prompt, model, participant=None):
    """Read a selected participant's sensory record. Conflicts abstain."""
    if "role_counts" not in model or NL not in prompt:
        return None
    rows, query = lines(prompt)
    if participant is None:
        marker = model["event_query"].tolist()
        if (
            len(query) < 2
            or query[0] != int(model["event_article"])
            or query[2 : 2 + len(marker)] != marker
        ):
            return None
        participant = query[1]
    records = set()
    verbs = model["event_verbs"].tolist()
    for row in rows:
        if participant not in row:
            continue
        pos = select(row, WITNESS, model)
        if (
            pos is not None
            and row[pos] == participant
            and pos + 1 < len(row)
            and row[pos + 1] in verbs
        ):
            records.add(verbs.index(row[pos + 1]))
    return records.pop() if len(records) == 1 else None


def steer(p, model, event, previous):
    """Apply B to the legal mixture. Unseen contexts and absent records abstain."""
    if event is None:
        return p
    lo, hi = model["event_ptr"][previous : previous + 2]
    if lo == hi:
        return p
    result = p.copy()
    tokens = model["event_tokens"][lo:hi]
    result[tokens] *= np.exp(model["event_votes"][event, lo:hi])
    return result / result.sum()
