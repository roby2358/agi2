"""Build and replay a passage-level inverted index of surface relations."""

from pathlib import Path
from collections import Counter, defaultdict
import re, json, gzip, sys, hashlib

ROOT = Path(__file__).resolve().parents[2]
words = set((ROOT / "semantic/resources/training/primer_words.txt").read_text().split())
# The last slot after these frames is deliberately limited to a single word.
frames = {
    "named": r"\b([a-z]+) (?:named|called) ([a-z]+)\b",
    "in": r"\b([a-z]+) in (?:the|a|an) ([a-z]+)\b",
    "on": r"\b([a-z]+) on (?:the|a|an) ([a-z]+)\b",
    "with": r"\b([a-z]+) with (?:his|her|the|a) ([a-z]+)\b",
    "wants": r"\b([a-z]+) (?:wants|wanted|liked|loved|likes|loves) to ([a-z]+)\b",
    "is": r"\b([a-z]+) (?:is|was|were|are) (?:very )?([a-z]+)\b",
    "modifies": r"\b(?:a|an|the) ([a-z]+) ([a-z]+)(?=[.,!?:;]| (?:and|who|that|in|on|named|with|to|was|is)\b)",
}
exclude = set(
    "a an the his her their my our in on to and who that was is are were not very".split()
)
patterns = {k: re.compile("(?=" + v + ")") for k, v in frames.items()}


def extract(text):
    text = " ".join(text.lower().split())
    return {
        (a, v, b)
        for v, p in patterns.items()
        for a, b in p.findall(text)
        if a in words
        and b in words
        and a != b
        and a not in exclude
        and b not in exclude
    }


# Story number, source, relation, answer, checked against the first paragraph.
audit = [
    (0, "play", "in", "park"),
    (0, "tree", "with", "swing"),
    (1, "girl", "named", "lily"),
    (2, "big", "modifies", "tower"),
    (3, "puppy", "named", "max"),
    (4, "cat", "named", "tom"),
    (5, "girl", "named", "clara"),
    (6, "cheap", "modifies", "whistle"),
    (7, "timmy", "wants", "dream"),
    (8, "lived", "in", "tree"),
    (9, "boy", "named", "tim"),
    (10, "little", "modifies", "mouse"),
    (11, "bin", "is", "empty"),
    (12, "bunny", "named", "benny"),
    (13, "go", "to", "library"),
    (14, "boy", "named", "tim"),
    (15, "went", "to", "park"),
    (16, "pink", "modifies", "dress"),
    (17, "dog", "named", "bobo"),
    (18, "beetle", "named", "betsy"),
    (19, "sam", "friend", "meg"),
    (20, "duck", "named", "daisy"),
]
senses = {
    "park": [(0, "recreation area"), (908, "leave a vehicle")],
    "watch": [(1868, "timepiece"), (9, "observe")],
    "swing": [(0, "play equipment"), (0, "move back and forth")],
}


def build():
    path = ROOT / "samples/data00.json"
    stories = json.loads(path.read_text())
    counts = Counter()
    docs = defaultdict(list)
    for i in range(2000, 12000):
        text = stories[i]["story"]
        counts.update(re.findall("[a-z]+", text.lower()))
        for triple in sorted(extract(text)):
            docs[triple].append(i)
    vocab = sorted(words, key=lambda w: (-counts[w], w))
    rows = [[*k, v] for k, v in sorted(docs.items())]
    data = dict(
        vocab=vocab,
        rows=rows,
        source=hashlib.sha256(path.read_bytes()).hexdigest(),
        queries=[
            (
                i,
                a,
                v,
                b,
                sorted(
                    y for x, r, y in extract(stories[i]["story"]) if x == a and r == v
                ),
            )
            for i, a, v, b in audit
        ],
        senses=senses,
    )
    Path("index.json.gz").write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))


def evaluate():
    data = json.loads(gzip.decompress(Path("index.json.gz").read_bytes()))
    result = {}
    for size in (1000, 3000):
        vocab = set(data["vocab"][:size])
        graph = defaultdict(set)
        roles = defaultdict(set)
        docs = defaultdict(set)
        passages = set()
        choices = defaultdict(Counter)
        prior = defaultdict(Counter)
        for a, v, b, ids in data["rows"]:
            if a not in vocab or b not in vocab:
                continue
            graph[a].add(b)
            graph[b].add(a)
            roles[a].add(("out", v))
            roles[b].add(("in", v))
            docs[a].update(ids)
            docs[b].update(ids)
            passages.update(ids)
            choices[a, v][b] = len(ids)
            prior[v][b] += len(ids)
        left = set(graph)
        components = []
        while left:
            stack = [left.pop()]
            n = 0
            while stack:
                unseen = graph[stack.pop()] & left
                left -= unseen
                stack.extend(unseen)
                n += 1
            components.append(n)

        def hits(index):
            return sum(
                b in dict(index[a, v].most_common(3))
                for _, a, v, b, _ in data["queries"]
            )

        result[size] = dict(
            forms=size,
            connected=len(graph),
            isolated=size - len(graph),
            components=sorted(components, reverse=True),
            passages=len(passages),
            distinct_triples=sum(map(len, choices.values())),
            roles=sum(map(len, roles.values())),
            repeated=sum(len(d) >= 2 for d in docs.values()),
            top3=hits(choices),
            prior3=sum(
                b in dict(prior[v].most_common(3)) for i, a, v, b, _ in data["queries"]
            ),
            local=sum(
                b in ys and a in vocab and b in vocab
                for i, a, v, b, ys in data["queries"]
            ),
            checked=len(audit),
        )
        assert not passages.intersection(range(2000))
    print(result)
    if len(sys.argv) == 3:
        print(choices[tuple(sys.argv[1:])].most_common(10))
    else:
        Path("results.json").write_text(
            json.dumps(
                dict(metrics=result, queries=data["queries"], senses=senses), indent=2
            )
            + "\n"
        )


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
    evaluate()
