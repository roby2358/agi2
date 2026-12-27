"""Separate the information in a known endpoint from causal destination selection."""

from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from corpus import encode, split, V, NL
import model as core
from lexical import tokenizer
from transfer_check import losses, compare_poems


def oracle(held, model):
    # This diagnostic scores only the sparse bridge value, never the generator.
    ptr = model["bridge_ptr"]
    n = known = 0
    left_hits = oracle_hits = 0
    for seq in held:
        for a, b, c in zip(seq, seq[1:], seq[2:]):
            if min(a, b, c) <= NL:
                continue
            n += 1
            lo, hi = ptr[a : a + 2]
            right = model["bridge_right"][lo:hi]
            index = np.searchsorted(right, c)
            if index == len(right) or right[index] != c:
                continue
            known += 1
            values = model["bridge_values"][lo:hi]
            prior = np.exp(model["bridge_prior"][lo:hi])
            left_hits += int((prior @ values).argmax() == b)
            oracle_hits += int(values[index].argmax() == b)
    return dict(triples=n, known=known, left_hits=left_hits, oracle_hits=oracle_hits)


def main():
    tok = tokenizer()
    train, held = [[np.array(encode(tok, p)) for p in poems] for poems in split()]
    model = core.load("loop")
    baseline = dict(model)
    baseline.pop("bridge_ptr")
    seen = np.zeros((V, V), bool)
    for seq in train:
        seen[seq[:-1], seq[1:]] = True
    result = dict(
        rows=len(model["bridge_right"]),
        oracle=oracle(held, model),
        baseline=losses(held, baseline, seen),
        bridge=losses(held, model, seen),
    )
    original = core.bridge_votes

    def left(ids, attention, trace, m, last=False):
        return original(
            ids, attention, trace, dict(m, advance=np.zeros_like(m["advance"])), last
        )

    with patch.object(core, "bridge_votes", left):
        result["left"] = losses(held, model, seen)
        print(result, flush=True)
        result["left_paired"] = compare_poems(tok, baseline, model)
    result["paired"] = compare_poems(tok, baseline, model)
    print(result)
    Path(__file__).with_name("bridge_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
