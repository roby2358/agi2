"""Compare explicitly supplied frames on the same frozen eight-word space."""

import json
import numpy as np
from geometry import ROOT, PAIRS, build, counts, space, unit
from material_svd import coefficients, score


def occurrences(seqs, ids):
    n = len(ids)
    return sum(
        int(np.all(np.lib.stride_tricks.sliding_window_view(s, n) == ids, axis=1).sum())
        for s in seqs
        if len(s) >= n
    )


def prompts(x, cue):
    shared = np.tile(cue.ravel(), (len(x), 1))
    return dict(pooled=unit(x + cue.sum(0)), slots=np.column_stack((x, shared)))


def main():
    _, v, seqs, _ = build()
    emb = space(counts(seqs, 8))
    x = emb[[v[w] for w in PAIRS[::2]]]
    frames = {"bare": x}
    hits = {}
    for phrase in ["is made of", "of made is", "is near the", "made of"]:
        ids = [v[w] for w in phrase.split()]
        hits[phrase] = occurrences(seqs, ids)
        for kind, data in prompts(x, emb[ids]).items():
            frames[phrase + " " + kind] = data
    out = {"counts": hits}
    for material in ["dirt", "soil"]:
        pairs = PAIRS.copy()
        pairs[5] = material
        targets = np.array([v[w] for w in pairs[1::2]])
        y = emb[targets]
        out[material] = {}
        for label, data in frames.items():
            result = score(coefficients(data, 7) @ y, emb, targets, list(v))
            out[material][label] = result
            print(
                material,
                label,
                result["median_rank"],
                result["material_first"],
                result["ranks"],
            )
    print(hits)
    (ROOT / "frame.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
