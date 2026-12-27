"""Keep causal bridge attention and replace its projected rows by sparse histograms."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import model as core
from corpus import V, split, encode
from ex97aj.study import count_rows
from lexical import tokenizer
from transfer_check import losses


def sparse_model(model, keys, counts):
    # Check that row r refers to the same endpoint pair in both forms.
    np.testing.assert_array_equal(keys % V, model["bridge_right"])
    np.testing.assert_array_equal(
        np.searchsorted(keys, np.arange(V + 1) * V), model["bridge_ptr"]
    )
    support = counts.sum(1).A1
    np.testing.assert_allclose(np.log(support), model["bridge_prior"], atol=1e-6)
    values = counts.multiply((1 / support)[:, None]).astype("f").tocsr()
    return dict(model, bridge_values=values)


def main():
    tok = tokenizer()
    train, held = split()
    model = core.load("loop")
    keys, counts = count_rows(tok, train)
    exact = sparse_model(model, keys, counts)
    seen = np.zeros((V, V), bool)
    for poem in train:
        seq = np.asarray(encode(tok, poem))
        seen[seq[:-1], seq[1:]] = True
    held = [np.asarray(encode(tok, p)) for p in held]
    result = dict(rows=len(keys), cells=counts.nnz)
    # Left control uses zero destination keys only inside bridge attention.
    # The core helper uses the same advance table for another vote, so
    # separate that control by replacing only the bridge function.
    original = core.bridge_votes
    zeros = np.zeros_like(model["advance"])

    def left(ids, attention, trace, active, last=False):
        return reader(ids, attention, trace, dict(active, advance=zeros), last)

    # Reconstruct the old projection here so the parent needs no legacy mode.
    logs = counts.log1p()
    axes = core.successor_basis((logs.T @ logs).toarray(), 64)[0].astype("f")
    projected = dict(model, bridge_values=exact["bridge_values"] @ axes)

    def compressed(ids, attention, trace, active, last=False):
        return original(ids, attention, trace, active, last) @ axes.T

    for label, arm, reader in [
        ("sparse", exact, original),
        ("rank64", projected, compressed),
    ]:
        with patch.object(core, "bridge_votes", reader):
            result[label] = losses(held, arm, seen)
        print(label, result[label], flush=True)
        with patch.object(core, "bridge_votes", left):
            result[label + "_left"] = losses(held, arm, seen)
            print(label + "_left", result[label + "_left"], flush=True)
    baseline = dict(model)
    baseline.pop("bridge_ptr")
    result["none"] = losses(held, baseline, seen)
    print("none", result["none"])
    Path(__file__).with_name("results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
