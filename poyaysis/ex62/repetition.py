"""Count repeated trigrams in the actual 24 output IDs, before decoding."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex60"))
from block import PROMPTS, load
from block import generate as generate60
from play import generate, models

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ex59 import model
from ex59.decoding import pick


class Capture:
    def __init__(self, tok):
        self.encode = tok.encode

    def decode(self, ids):
        seq = ids[-24:]
        return len(seq) - 2 - len(set(zip(seq, seq[1:], seq[2:])))


def check():
    assert pick(np.array([1.0, 0.4]), [0]) == 1
    assert pick(np.array([-0.2, -0.4]), [0]) == 1
    assert pick(np.array([1.0, 0.4]), [0], 1) == 0
    tok, x, u, w = model.load()
    probe = Capture(tok)
    block = (probe, *load()[1:])
    m62 = dict(models(HERE))["incremental"]
    m63 = dict(models(HERE.parent / "ex63"))["damped4"]
    report = {}
    for k in (1, 4):
        report[k] = {
            "ex59": [model.generate(probe, x, u, w, p, penalty=k) for p in PROMPTS],
            "ex60": [generate60(block, "D", p, penalty=k) for p in PROMPTS],
            "ex62": [generate(probe, x, "incremental", m62, p, k) for p in PROMPTS],
            "ex63": [generate(probe, x, "damped4", m63, p, k) for p in PROMPTS],
        }
    print(report)
    (HERE / "repetition.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    check()
