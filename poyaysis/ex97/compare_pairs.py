"""Compare fixed counting rules on inner validation poems without saving checkpoints."""

import json
from pathlib import Path
import numpy as np
from corpus import encode, fit_vocabulary, split
from compile_model import compile_shared, compile_head
from evaluate import bits, prior_middle


def main():
    poems, _ = split()
    train, validation = poems[:-35], poems[-35:]
    tok = fit_vocabulary(train)
    seqs = [np.array(encode(tok, p)) for p in train]
    test = [np.array(encode(tok, p)) for p in validation]
    n = sum(len(s) - 1 for s in test)
    shared = compile_shared(seqs, tok)
    scores = {}
    for rule in ("raw", "positive", "signed"):
        model = compile_head(seqs, shared, rule)
        scores[rule] = float(bits(test, prior_middle(model), True) / n)
        print(rule, scores[rule], flush=True)
    result = dict(
        training_poems=len(train),
        validation_poems=len(validation),
        targets=n,
        bits_per_token=scores,
        winner=min(scores, key=scores.get),
    )
    Path(__file__).with_name("pair_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
