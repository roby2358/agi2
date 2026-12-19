"""Compile word-internal BPE and independent role counts from TinyStories."""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ex51.graphs import read


def roles(rows):
    result = defaultdict(Counter)
    for story in rows.values():
        for sentence in story:
            for subject, verb, obj in sentence:
                for name, side in [(subject, "S"), (obj, "O")]:
                    if re.fullmatch("[a-z]+", name):
                        result[name][side + ":" + verb] += 1
    return dict(result)


def load_counts():
    seen = set()
    fit = read(0, 80000, seen)
    test = read(80000, 100000, seen)
    return dict(train=roles(fit), test=roles(test), sizes=[len(fit), len(test)])


def build():
    fit = read(0, 80000, set())
    data = json.loads((HERE.parents[1] / "samples/data00.json").read_text())
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=8192,
        special_tokens=["[UNK]"],
        continuing_subword_prefix="##",
        end_of_word_suffix="</w>",
        show_progress=False,
    )
    tokenizer.train_from_iterator((data[i]["story"] for i in fit), trainer)
    tokenizer.save(str(HERE / "bpe.json"))
    print(tokenizer.get_vocab_size())


if __name__ == "__main__":
    build()
