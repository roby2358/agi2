"""Compare transfer with no vote and with endpoint retrieval alone."""

import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch
import numpy as np
import model as core
from address_check import paired
from corpus import encode, split, V, SPECIAL
from evaluate import evaluation_batches
from lexical import tokenizer


def losses(seqs, model, seen):
    all_bits, novel_bits = [], []
    for ids, y, valid, active in evaluation_batches(seqs, model):
        p, _ = core.distribution(ids, active, True, False)
        bits = -np.log2(
            np.take_along_axis(p, y[..., None], axis=-1)[..., 0][valid].astype(float)
        )
        novel = valid & (ids >= len(SPECIAL)) & (y >= len(SPECIAL)) & ~seen[ids, y]
        all_bits.extend(bits)
        novel_bits.extend(bits[novel[valid]])
    return dict(
        n=len(all_bits),
        bits=float(np.mean(all_bits)),
        novel_n=len(novel_bits),
        novel_bits=float(np.mean(novel_bits)),
    )


def compare_poems(tok, control, model):
    report = paired(tok, control, model, nullcontext())
    report["baseline_mean"] = report.pop("fixed_mean")
    report["variant_mean"] = report.pop("contextual_mean")
    return report


def main():
    tok = tokenizer()
    model = core.load("loop")
    model.pop("bridge_ptr", None)
    control = dict(model)
    control.pop("transition")
    train, held = [[np.array(encode(tok, p)) for p in poems] for poems in split()]
    seen = np.zeros((V, V), bool)
    for seq in train:
        seen[seq[:-1], seq[1:]] = True
    result = {
        "baseline": losses(held, control, seen),
        "transfer": losses(held, model, seen),
    }
    with patch.object(
        core, "transfer_votes", partial(core.transfer_votes, difference=False)
    ):
        result["endpoint"] = losses(held, model, seen)
        result["endpoint_paired"] = compare_poems(tok, control, model)
    print(result, flush=True)
    result["paired"] = compare_poems(tok, control, model)
    print(result["paired"])
    Path(__file__).with_name("transfer_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
