import gzip
import json
import multiprocessing
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from generate import CACHE, NAMES, SEEDS, TOK, pack, prompts


class Sources:
    def __init__(self, stories):
        def entries(row, ids):
            b = pack(ids)
            for j in range(0, len(b), 2):
                yield (
                    b[j : j + 160]
                    + b"\xff"
                    + int(row).to_bytes(4, "big")
                    + (j // 2).to_bytes(4, "big")
                )

        self.index = sorted(
            x for row, ids in stories.items() for x in entries(row, ids)
        )

    @lru_cache(100000)
    def longest(self, key):
        i = bisect_left(self.index, key)
        length, row, pos = 0, None, None
        for item in self.index[max(0, i - 1) : i + 1]:
            j = 0
            while j < len(key) and item[j] == key[j]:
                j += 1
            if j // 2 > length:
                length, row, pos = (
                    j // 2,
                    int.from_bytes(item[-8:-4], "big"),
                    int.from_bytes(item[-4:], "big"),
                )
        return length, row, pos

    def audit(self, prompt, ids):
        b = pack(ids)
        matches = [self.longest(b[2 * i :]) for i in range(len(ids))]
        lengths = [m[0] for m in matches]
        spans = []
        covered = end = 0
        for i, (n, row, pos) in enumerate(matches):
            if n >= 12 and i + n > end:
                spans.append([i, i + n, row, pos])
                covered += i + n - max(i, end)
                end = i + n
        extension = max(
            [0]
            + [
                self.longest(pack(prompt[-j:]) + b)[0] - j
                for j in range(1, min(16, len(prompt)) + 1)
            ]
        )
        best = lengths.index(max(lengths))
        return dict(
            source=[best, *matches[best]],
            novel4=sum(n < 4 for n in lengths[:-3]) / (len(lengths) - 3),
            novel8=sum(n < 8 for n in lengths[:-7]) / (len(lengths) - 7),
            longest=max(lengths),
            coverage=covered / len(ids),
            spans=spans,
            extension=extension,
        )


def loop_size(ids):
    # Longest whole tandem repeat, at least three units of four or more tokens.
    best = 0
    for period in range(4, len(ids) // 3 + 1):
        run = 0
        for a, b in zip(ids, ids[period:]):
            run = run + 1 if a == b else 0
            if run >= period * 2:
                best = max(best, (1 + run // period) * period)
    return best


def grams(ids):
    return list(zip(ids, ids[1:], ids[2:], ids[3:]))


def metrics(sources, prompt, ids):
    g = grams(ids)
    echo = set(grams(prompt))
    text = TOK.decode(ids)
    return dict(
        text=text,
        malformed=int("�" in text),
        short=int(len(ids) < 64),
        repeat=1 - len(set(g)) / len(g),
        distinct=len(set(ids)),
        echo=sum(t in echo for t in g) / len(g),
        loop=loop_size(ids),
        **sources.audit(prompt, ids),
    )


def audit(job):
    name, seed, mode = job
    stem = f"{name}{seed}_{mode}"
    rows = json.loads((CACHE / f"{stem}.json").read_text())
    with gzip.open(CACHE / f"{stem}.jsonl.gz", "wt") as out:
        for i, (p, r) in enumerate(zip(test, rows, strict=True)):
            record = dict(
                i=i,
                name=name,
                seed=seed,
                mode=mode,
                correct=int(r["top"] == p["actual"][0]),
                **r,
                **metrics(index, p["prompt"], r["ids"]),
            )
            print(json.dumps(record), file=out)
    print(stem, flush=True)


if __name__ == "__main__":
    test = prompts()[100:]
    index = Sources(json.loads((CACHE / "sources.json").read_bytes()))
    jobs = [
        (n, s, m) for m in ("greedy", "penalty", "sample") for n in NAMES for s in SEEDS
    ]
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(audit, jobs))
