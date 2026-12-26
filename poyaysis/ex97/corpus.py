"""Verse preparation. No merges across word boundaries."""

from collections import Counter
from pathlib import Path
import json
import random
import re

from tokenizers import Tokenizer, models, trainers

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
SPECIAL = ["<start>", "<nl>", ",", ".", "!", "?"]
START, NL = 0, 1
V = 2048


def normalize(text):
    text = text.lower().replace("’", "'").replace("&", " and ")
    text = re.sub(r"--+|[:;]", ",", text).replace("-", " ")
    parts = re.findall("[a-z]+(?:'[a-z]+)*|[,.!?]", text)
    return re.sub(r" ([,.!?])", r"\1", " ".join(parts))


def poems(source):
    verse = []
    blank = False
    in_note = False
    for raw in source.splitlines():
        line = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        if not line or line.isdigit():
            blank = True
            continue
        if in_note or line.startswith("["):
            in_note = "]" not in line
            blank = True
            continue
        if not indent:
            if verse:
                yield "\n".join(verse)
            verse = []
            blank = False
            continue
        if line == "Walt Whitman":
            continue
        if indent == 6 and verse and not blank:
            verse[-1] = normalize(verse[-1] + " " + line)
            continue
        if verse and blank:
            verse.append("")
        verse.append(normalize(line))
        blank = False
    if verse:
        yield "\n".join(verse)


def split():
    source = (ROOT.parents[1] / "samples/whitman.txt").read_text()
    data = list(poems(source))
    random.Random(97).shuffle(data)
    cut = round(len(data) / 10)
    return data[cut:], data[:cut]


def words(text):
    return re.findall("[a-z]+(?:'[a-z]+)*", text)


def fit_vocabulary(train):
    counts = Counter(w for poem in train for w in words(poem))
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    trainer = trainers.BpeTrainer(
        vocab_size=V,
        end_of_word_suffix="</w>",
        special_tokens=SPECIAL + ["<unk>"],
        show_progress=False,
    )
    tok.train_from_iterator(
        (w for w, n in counts.items() for _ in range(n)), trainer=trainer
    )
    # The trainer assigns single-letter word endings in hash order.
    # Keep the initial experiment's IDs for the random sketch and seeded draws.
    config = json.loads(tok.to_str())
    vocab = config["model"]["vocab"]
    endings = [c + "</w>" for c in "etsldygranohwcpkbxmuizf" if c + "</w>" in vocab]
    vocab.update(zip(endings, sorted(vocab[t] for t in endings)))
    return Tokenizer.from_str(json.dumps(config))


def vocabulary(train):
    tok = fit_vocabulary(train)
    tok.save(str(BUILD / "tokens.json"))
    return tok


def encode(tok, text):
    ids = [START]
    for line in text.split("\n"):
        for part in re.findall("[a-z]+(?:'[a-z]+)*|[,.!?]", normalize(line)):
            ids.extend(tok.encode(part).ids)
        ids.append(NL)
    return ids[:-1]


def decode(tok, ids):
    pieces = [tok.id_to_token(int(i)) for i in ids if i != START]
    s = "".join(pieces).replace("</w>", " ").replace("<nl>", "\n")
    text = re.sub(r" *([,.!?]) *", r"\1 ", s)
    return "\n".join(line.strip() for line in text.split("\n")).rstrip()
