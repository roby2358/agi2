"""Paired generation study, including independent held-out corpus statistics."""

import json
import numpy as np
from solver import proposal, ROOT, LENGTH, MODES, load_space, solve, unit, calibration
from semantic import STOP, affinity, incidence, counts
from heads import histogram, flatten
from run import load


def windows(rows, n):
    pairs = []
    for row in rows:
        if len(row) >= 72:
            mid = len(row) // 2
            pairs.append(row[mid - 24 : mid + LENGTH])
        if len(pairs) == n:
            break
    x = np.stack(pairs)
    assert len(x) == n
    return x[:, :24], x[:, 24:]


def references(rows, n):
    docs = incidence(rows, np.arange(n), n)
    association = affinity(counts(docs), len(rows))
    c = histogram(flatten(rows), n, 1).astype(float)
    prior = (c.sum(0) + 1) / (c.sum() + n)
    logp = np.log2((c + 10 * prior) / (c.sum(1, keepdims=True) + 10))
    return association, logp


def repeated_pairs(call, answer):
    past = list(call)
    seen = set(zip(past, past[1:]))
    repeats = 0
    for token in answer:
        pair = (past[-1], token)
        repeats += pair in seen
        seen.add(pair)
        past.append(token)
    return repeats / len(answer)


def evaluate(calls, y, space, profiles, content, refs):
    assoc, logp = refs
    wrong = np.roll(calls, 1, axis=0)

    def topic(x):
        mask = content[x]
        evidence = assoc[x[:, :, None], y[:, None, :]] * mask[:, :, None]
        return evidence.sum(1) / mask.sum(1, keepdims=True).clip(1)

    delta = (topic(calls) - topic(wrong)) * content[y]
    previous = np.column_stack((calls[:, -1], y[:, :-1]))
    sim = np.stack(
        [(unit(z[calls].sum(1)) * unit(z[y].sum(1))).sum(1) for z in space], axis=1
    )
    target = np.array(profiles[-1]["real"])
    return dict(
        topic=delta.mean(1),
        ending=delta[:, -4:].mean(1),
        bits=-logp[previous, y].mean(1),
        repeat_pair=np.array([repeated_pairs(a, b) for a, b in zip(calls, y)]),
        repeat_word=np.array([1 - len(set(b)) / len(b) for b in y]),
        reused_content=((y[:, :, None] == calls[:, None, :]).any(2) & content[y]).mean(
            1
        ),
        profile_mae=np.abs(sim - target).mean(1),
        above_ceiling=(sim.mean(1) > profiles[-1]["upper"][1]).astype(float),
        broad=sim[:, 3],
    )


def paired(before, after):
    out = {}
    for k in before:
        d = after[k] - before[k]
        out[k] = dict(change=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))))
    return out


def coverage(heads, calls, actual, content):
    """Test proposal availability along genuine prefixes, avoiding rollout drift."""
    hits = np.zeros_like(actual, dtype=bool)
    for i, (x, y) in enumerate(zip(calls, actual, strict=True)):
        prefix = list(x)
        for j, token in enumerate(y):
            ids, _ = proposal(heads, prefix)
            hits[i, j] = token in ids
            prefix.append(token)
    return {
        name: dict(
            count=int(mask.sum()),
            hits=int(hits[mask].sum()),
            rate=float(hits[mask].mean()),
        )
        for name, mask in {
            "known": actual != 0,
            "content": content[actual],
            "other_known": (actual != 0) & ~content[actual],
        }.items()
    }


def main():
    terms, space, heads = load_space()
    vocab, rows = load()
    assert terms == ["<unk>", *vocab]
    profiles = calibration(space, *windows(rows[:90000], 12000))
    calls, actual = windows(rows[90000:90500], 300)
    refs = references(rows[90500:], len(terms))
    content = np.array([i > 0 and w not in STOP for i, w in enumerate(terms)])

    def show(row):
        return " ".join(terms[i] for i in row)

    examples = [dict(call=show(x), seed=108 + i) for i, x in enumerate(calls[:10])]
    stats = {}
    for mode in [*MODES, "actual"]:
        y = (
            actual
            if mode == "actual"
            else np.array(
                [
                    solve(heads, space, profiles, x, 108 + i, mode)
                    for i, x in enumerate(calls)
                ]
            )
        )
        if mode == "C":
            without_exclusion = y.copy()
        if mode == "D":
            changed = int(np.any(without_exclusion != y, axis=1).sum())
        stats[mode] = evaluate(calls, y, space, profiles, content, refs)
        for case, answer in zip(examples, y[:10]):
            case[mode] = show(answer)
        print(mode, {k: round(v.mean(), 5) for k, v in stats[mode].items()}, flush=True)
    report = dict(
        proposal_coverage=coverage(heads, calls, actual, content),
        changed_by_exclusion=changed,
        profiles=profiles,
        calls=len(calls),
        reference_stories=len(rows[90500:]),
        metrics={
            mode: {k: float(v.mean()) for k, v in s.items()}
            for mode, s in stats.items()
        },
        paired={
            a + "_" + b: paired(stats[a], stats[b]) for a, b in ["AD", "BC", "CD", "BD"]
        },
        examples=examples,
    )
    (ROOT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "example.txt").write_text(
        "/mode all\n" + "".join(f"/seed {x['seed']}\n{x['call']}\n" for x in examples)
    )


if __name__ == "__main__":
    main()
