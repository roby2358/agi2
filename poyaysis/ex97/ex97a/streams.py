"""Character-stream BPE and its whole-unit projection."""

from collections import Counter
from pathlib import Path
import json
import re
import sys

from tokenizers import Tokenizer, models, trainers

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
sys.path.insert(0, str(ROOT.parent))
from corpus import split, words

ARMS = "ABCDEF"
LIMIT = 4096
MIN_COUNT = 3
START = "<start>"
WORD = r"[a-z]+(?:'[a-z]+)*"
PART = re.compile(WORD + r"|[,.!?\n]")
ALPHABET = "abcdefghijklmnopqrstuvwxyz' ,.!?\n"


def cut(text, keep):
    start = 0
    for m in re.finditer(WORD, text):
        if m[0] not in keep:
            if text[start : m.start()].strip(" "):
                yield text[start : m.start()].strip(" ")
            start = m.end()
    if text[start:].strip(" "):
        yield text[start:].strip(" ")


class Stream:
    def __init__(self, tok):
        self.tok = tok
        self.labels = [tok.id_to_token(i) for i in range(tok.get_vocab_size())]

    def encode(self, text):
        ids = self.tok.encode(text).ids
        if self.decode(ids) != text:
            raise ValueError("Use normalized lowercase verse")
        return ids

    def decode(self, ids):
        return "".join(self.labels[i] for i in ids if i)


def train_stream(passages, name):
    tok = Tokenizer(models.BPE())
    trainer = trainers.BpeTrainer(
        vocab_size=LIMIT,
        initial_alphabet=list(ALPHABET),
        special_tokens=[START],
        show_progress=False,
    )
    tok.train_from_iterator(passages, trainer=trainer)
    tok.save(str(BUILD / f"{name}.json"))
    return Stream(tok)


def whole_units(stream, train):
    # Only accept a surface form witnessed as a complete span in the
    # construction set. A spelling like 'ing' needs a standalone occurrence.
    candidates = {s.strip(" ") for s in stream.labels[1:] if s.strip(" ")}
    found = set()
    max_len = max(map(len, candidates))
    for poem in train:
        spans = list(PART.finditer(poem))
        for i, m in enumerate(spans):
            for j in range(i, len(spans)):
                if spans[j].end() - m.start() > max_len:
                    break
                s = poem[m.start() : spans[j].end()]
                if s in candidates:
                    found.add(s)
    return [START] + sorted(found | set(",.!?\n"))


class Whole:
    def __init__(self, labels):
        self.labels = labels
        self.ids = {s: i for i, s in enumerate(labels)}
        self.width = max(len(PART.findall(s)) for s in labels)

    def segment(self, text):
        # Greedy longest complete span. None marks a discarded word.
        spans = list(PART.finditer(text))
        i = 0
        while i < len(spans):
            for j in range(min(len(spans), i + self.width), i, -1):
                token = text[spans[i].start() : spans[j - 1].end()]
                if token in self.ids:
                    yield self.ids[token]
                    i = j
                    break
            else:
                yield None
                i += 1

    def encode(self, text):
        ids = list(self.segment(text))
        if None in ids:
            raise ValueError("Prompt contains a word outside B. Try i see or the sea.")
        return ids

    def decode(self, ids):
        parts = []
        for i in ids:
            if not i:
                continue
            s = self.labels[i]
            if parts and not parts[-1].endswith("\n") and s[0].isalpha():
                parts.append(" ")
            parts.append(s)
        return "".join(parts)


def segments(codec, text):
    if isinstance(codec, Whole):
        ids = []
        for i in codec.segment(text):
            if i is not None:
                ids.append(i)
                continue
            if ids:
                yield ids
                ids = []
        if ids:
            yield ids
    else:
        yield codec.encode(text)


def load(name):
    if name in ("E", "F"):
        name = "D"
    path = BUILD / f"{name}.json"
    if name in ("B", "D"):
        return Whole(json.loads(path.read_text()))
    return Stream(Tokenizer.from_file(str(path)))


def fill(b, counts):
    # Preserve phrase choices. Resolve frequency ties alphabetically.
    missing = sorted(counts.keys() - b.ids.keys(), key=lambda w: (-counts[w], w))
    return Whole(b.labels + missing[: LIMIT - len(b.labels)])


def train_codecs(train):
    counts = Counter(w for s in train for w in words(s))
    keep = {w for w, n in counts.items() if n >= MIN_COUNT}
    filtered = [part for s in train for part in cut(s, keep)]
    a = train_stream(train, "A")
    b = Whole(whole_units(a, train))
    (BUILD / "B.json").write_text(json.dumps(b.labels))
    c = train_stream(filtered, "C")
    d = fill(b, counts)
    (BUILD / "D.json").write_text(json.dumps(d.labels))
    return [("A", a, train), ("B", b, train), ("C", c, filtered), ("D", d, train)]
