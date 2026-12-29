from pathlib import Path
from collections import Counter, defaultdict
import re
import numpy as np

ROOT = Path(__file__).parent
SOURCE = ROOT.parents[1] / "samples/whitman.txt"
H = (1, 2, 4, 8, 16)


def words(line):
    return re.findall(
        "[a-z]+",
        re.sub("(?<=[a-z])['’](?=[a-z])", "", line.lower().replace("&", " and ")),
    )


def poems():
    title = ""
    poem = []
    note = False
    for line in SOURCE.read_text().splitlines():
        name = line.strip()
        if note or name.startswith("["):
            note = "]" not in line
        elif name and not name.isdigit() and name != "Walt Whitman":
            if line[0].isspace():
                if words(line):
                    poem.append(words(line))
            else:
                if poem:
                    yield title, poem
                title = " ".join(words(line))
                poem = []
    if poem:
        yield title, poem


def split():
    books = list(poems())
    parent = list(range(len(books)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    seen = {}
    for i, (title, lines) in enumerate(books):
        flat = sum(lines, [])
        for key in ([title] if title else []) + [
            tuple(flat[j : j + 8]) for j in range(len(flat) - 7)
        ]:
            parent[root(i)] = root(seen.setdefault(key, i))
    groups = defaultdict(list)
    for i, (_, lines) in enumerate(books):
        groups[root(i)].append((i, lines))
    rng = np.random.default_rng(113)
    ids = rng.permutation(list(groups))
    return [
        [(int(k), i, p) for k in keys for i, p in groups[k]]
        for keys in np.split(ids, [len(ids) * 4 // 10, len(ids) * 7 // 10])
    ]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-10)


def spaces(rows):
    counts = Counter(w for _, _, p in rows for line in p for w in line)
    terms = ["?"] + [w for w, n in counts.most_common(1024) if n >= 4]
    ix = {w: i for i, w in enumerate(terms)}
    enc = lambda line: np.array([ix.get(w, 0) for w in line], dtype=int)
    n = len(ix)
    table = np.zeros((n, n))
    pairs = np.zeros_like(table)
    for _, _, p in rows:
        for line in p:
            x = enc(line)
            np.add.at(table, (x[:, None], x), 1)
            np.add.at(table, (x, x), -1)
            np.add.at(pairs, (x[:-1], x[1:]), 1)
    table[0] = table[:, 0] = 0
    expect = np.outer(table.sum(1), table.sum(0)) / table.sum()
    s = np.log((table / expect.clip(1e-9)).clip(1)) * table / (table + 3)
    d, u = np.linalg.eigh(s @ s.T)
    e = unit(u[:, -48:] * d[-48:].clip(0) ** 0.25)
    e[0] = 0
    freq = np.array([counts[w] for w in terms])
    prior = freq / freq.sum()
    context = unit(np.sqrt(np.column_stack((pairs[:, :64], pairs.T[:, :64]))))
    return dict(
        terms=np.array(terms),
        ix=ix,
        enc=enc,
        e=e,
        f=freq,
        p=prior,
        grammar=context,
        pairs=pairs,
    )


if __name__ == "__main__":
    for splitrows in split():
        print(
            len(splitrows),
            len(set(k for k, i, p in splitrows)),
            sum(len(p) for k, i, p in splitrows),
            sum(max(0, len(p) - 32) for k, i, p in splitrows),
            len(spaces(splitrows)["e"]),
        )
