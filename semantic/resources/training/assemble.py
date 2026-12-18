"""Keep existing lessons and add seeded exercises through one million BPE tokens."""

import random
from pathlib import Path
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
bpe = Tokenizer.from_file(str(root.parents[2] / "poyaysis/tokenizer.json"))
rng = random.Random(16)


def exercises():
    names = "Ari Bo Cy Dia Eli Fay Gio Hal Ida Jo Kai Lou Mei Nia Ola Paz Quinn Rae Sal Teo Uma Val Wes Xia Yan Zev".split()
    while True:
        a, b, c, d, e, g = rng.sample(names, 6)
        i, j, k = rng.sample(range(2, 21), 3)
        yield f"{a} hired {b}. {b} hired {c}. In a second office {g} hired {e} and {d} hired {g}. Who corresponds to {b}? {g} does. Each hired one person and was hired by another. The endpoints each have only one recorded link."
        yield f"{a} counted {i} votes for the park, {j} for the pool and {k} for the library. Which proposal won a plurality? The {max([(i, 'park'), (j, 'pool'), (k, 'library')])[1]} received {max(i, j, k)} of {i + j + k} votes. Did it have an outright majority? {'Yes' if 2 * max(i, j, k) > i + j + k else 'No'}."
        yield f"{a} says {b} owns the old violin. {c} repeats the story to {d} and cites {a}. How many independent sources have we heard? One. Ask {b} for records before treating the claim as established."
        yield f"{a} walks {i} blocks east and {j} north. {b} starts at the same point and walks {k} east. How far apart are they along the grid? Their east coordinates differ by {abs(i - k)} blocks. Add {j} northward blocks to obtain {abs(i - k) + j}."
        yield f"{a} follows {b}. {b} follows {c}. Does {a} follow {c}? We need to know what follows means. In a strict ordering, later than is transitive. For accounts on a network the two links can exist without a third."
        yield f"{a} makes {i} payments of {j} coins and gets a single refund of {k}. What is the net expense? Multiply first to get {i * j} and subtract the refund once. The balance is {i * j - k} coins."
        yield f"{a} spotted {b} with the binoculars. Can we tell who held them? No. To give them to {a}, write “Using the binoculars, {a} spotted {b}.” To give them to {b}, write “{a} spotted {b}, who was carrying the binoculars.”"
        yield f"{a} selected {i} bags holding {j} green tiles each. {b} added {k} blue tiles to every bag. How many tiles are there? Each now holds {j + k}. There are {i * (j + k)} in all. Check by adding {i * j} green and {i * k} blue."


def count(text):
    return sum(len(bpe.encode(line).ids) for line in text.splitlines(keepends=True))


if __name__ == "__main__":
    files = [root / "corpus_plan.txt", root / "primer.txt"] + sorted(
        root.glob("corpus[0-9][0-9].txt")
    )
    assert len(files) == 22
    text = "\n\n".join(f.read_text(encoding="utf-8-sig").strip() for f in files)
    text = "\n".join(s.rstrip() for s in text.splitlines()) + "\n"
    n = count(text)
    seen = set()
    parts = [text]
    for item in exercises():
        if n >= 1000000:
            break
        if item not in seen:
            seen.add(item)
            parts.append("\n" + item + "\n")
            n += count(parts[-1])
    print(n, len(seen))
    (root / "corpus.txt").write_text("".join(parts))
