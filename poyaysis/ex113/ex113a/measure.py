"""A conditional word reader, explicit deletion scores and within-poem controls."""

import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from corpus import split, spaces, words, SOURCE, poems
from study import ci

ROOT = Path(__file__).parent


def joined():
    # Match parent parser exactly, preserving poem numbers. Only join lines
    # indented at least four more columns than the modal indentation.
    rows = []
    current = []
    note = False
    for line in SOURCE.read_text().splitlines():
        name = line.strip()
        if note or name.startswith("["):
            note = "]" not in line
        elif name and not name.isdigit() and name != "Walt Whitman":
            if line[0].isspace():
                if words(line):
                    current.append((len(line) - len(line.lstrip()), words(line)))
            elif current:
                rows.append(current)
                current = []
    if current:
        rows.append(current)
    out = []
    assert len(rows) == len(list(poems()))
    for raw, (_, p) in zip(rows, poems()):
        assert [w for n, w in raw] == p
        base = Counter(n for n, w in raw).most_common(1)[0][0]
        z = []
        for indent, w in raw:
            if z and indent >= base + 4:
                z[-1].extend(w)
            else:
                z.append(w.copy())
        out.append(z)
    return out


class Reader:
    # Each row supplies (first and second words of line A, first and second
    # words of line B). A missing cue is marginalized by pooling counts.
    def __init__(self, rows, slot):
        self.tables = defaultdict(Counter)
        self.slot = slot
        for _, _, p in rows:
            for a, b in zip(p, p[1:]):
                if min(len(a), len(b)) <= slot:
                    continue
                for w in (None, a[slot]):
                    for u in (None, b[0]):
                        self.tables[a[0], w, u][b[slot]] += 1
                self.tables[None, None, None][b[slot]] += 1
        self.n = {k: sum(v.values()) for k, v in self.tables.items()}

    def prob(self, a, w, u, v):
        # Absolute smoothing. Full contexts shrink to the mean of both
        # one-deletion readers, which shrink to the two-deletion reader.
        def count(key, p, mass=4):
            return (self.tables.get(key, {}).get(v, 0) + mass * p) / (
                self.n.get(key, 0) + mass
            )

        base = count((None, None, None), 1e-5, 1)
        neither = count((a, None, None), base)
        left = count((a, w, None), neither)
        right = count((a, None, u), neither)
        both = count((a, w, u), (left + right) / 2)
        return np.log2([both, left, right, neither])


def measures(test, reader, space, reverse=False, shuffle=False):
    rng = np.random.default_rng(1131)
    rows = []
    examples = []
    for g, i, p in test:
        seq = p[::-1] if reverse else p
        if shuffle:
            seq = [seq[k] for k in rng.permutation(len(seq))]
        slot = reader.slot
        ix = space["ix"]
        for j, (a, b) in enumerate(zip(seq, seq[1:])):
            if min(len(a), len(b)) <= slot or a[slot] not in ix:
                continue
            w = a[slot]
            u = b[0]
            v = b[slot]
            others = sorted(
                {
                    c[slot]
                    for k, c in enumerate(seq)
                    if abs(k - j) > 1
                    and len(c) > slot
                    and c[slot] != w
                    and c[slot] in ix
                }
            )
            if not others:
                continue
            candidates = [ix[o] for o in others]
            freq = space["f"]
            context = space["grammar"]
            cost = np.log(freq[candidates] / freq[ix[w]]) ** 2 + 2 * (
                1 - context[candidates] @ context[ix[w]]
            )
            donor = others[np.argmin(cost)]
            full = reader.prob(a[0], w, u, v)
            alt = reader.prob(a[0], donor, u, v)

            def interaction(z):
                return z[0] - z[1] - z[2] + z[3]

            change = interaction(full) - interaction(alt)
            rows.append(
                (
                    g,
                    i,
                    j,
                    change,
                    full[0] - alt[0],
                    w == v or donor == v,
                    a[0] == u,
                    full[0] - full[2],
                )
            )
            if not reverse and not shuffle and abs(change) > 1e-8:
                examples.append(
                    dict(
                        poem=i,
                        line=j,
                        source=" ".join(a),
                        following=" ".join(b),
                        substitute=donor,
                        delta=float(change),
                        gain=float(full[0] - alt[0]),
                    )
                )
    return np.array(rows), examples


def group(rows, col, subset=None):
    if subset is not None:
        rows = rows[subset]
    return {
        int(g): x[:, col].mean()
        for g in np.unique(rows[:, 0])
        if len(x := rows[rows[:, 0] == g])
    }


def summary(rows):
    def stats(sub):
        return dict(
            n=len(sub),
            groups=len(set(sub[:, 0])),
            interaction=ci(list(group(sub, 3).values())),
            gain=ci(list(group(sub, 4).values())),
            nonzero=int((abs(sub[:, 3]) > 1e-10).sum()),
            vs_deleted=ci(list(group(sub, 7).values())),
        )

    return dict(
        all=stats(rows),
        no_copy=stats(rows[rows[:, 5] == 0]),
        same_start=stats(rows[rows[:, 6] == 1]),
    )


def contrast(a, b, col=3):
    x = group(a, col)
    y = group(b, col)
    return ci([x[g] - y[g] for g in sorted(x.keys() & y.keys())])


def repetition(test, slot):
    # Expected adjacency under uniform random permutations of intact lines.
    values = defaultdict(lambda: np.zeros(4))
    for g, i, p in test:
        n = len(p)
        if n < 2:
            continue
        tokens = [tuple(line[:slot]) if len(line) >= slot else None for line in p]
        freq = Counter(t for t in tokens if t is not None)
        expected = sum(k * (k - 1) for k in freq.values()) / n
        observed = sum(a == b and a is not None for a, b in zip(tokens, tokens[1:]))
        values[g] += np.array([observed, expected, n - 1, observed > expected])
    a = np.array(list(values.values()))
    return dict(
        observed=int(a[:, 0].sum()),
        expected=float(a[:, 1].sum()),
        pairs=int(a[:, 2].sum()),
        groups=len(a),
        excess=ci((a[:, 0] - a[:, 1]) / a[:, 2]),
    )


def run():
    train, ind, test = split()
    merged = joined()
    space = spaces(train)
    results = {}
    for name, fit, held in [
        ("physical", ind, test),
        (
            "joined",
            [(g, i, merged[i]) for g, i, p in ind],
            [(g, i, merged[i]) for g, i, p in test],
        ),
    ]:
        results[name] = {"openings": [repetition(held, k) for k in (1, 2, 3)]}
        for slot in (1, 2):
            reader = Reader(fit, slot)
            normal, cases = measures(held, reader, space)
            reverse, _ = measures(
                held,
                Reader([(g, i, p[::-1]) for g, i, p in fit], slot),
                space,
                reverse=True,
            )
            scrambled, _ = measures(held, reader, space, shuffle=True)
            block = dict(
                forward=summary(normal),
                backward=summary(reverse),
                shuffle=summary(scrambled),
                vs_shuffle=contrast(normal, scrambled),
                vs_backward=contrast(normal, reverse),
            )
            results[name][slot + 1] = block
            if name == "physical" and slot == 1:
                cases.sort(key=lambda row: row["delta"])
                (ROOT / "examples.json").write_text(json.dumps(cases, indent=2) + "\n")
            print(name, slot + 1, block["forward"], block["vs_shuffle"], flush=True)
        print(results[name]["openings"])
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
