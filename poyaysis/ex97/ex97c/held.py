"""Score actual Whitman continuations, without supplied theme words."""

import json
import numpy as np
from discover import Discovery, MODES, ROOT, distribution
from streams import segments, split


def main():
    d = Discovery()
    windows = [
        seq[j : j + 18]
        for poem in split()[1]
        for seq in segments(d.codec, poem)
        for j in range(0, len(seq) - 17, 18)
    ]
    prefix = np.array([[0] + s[:-1] for s in windows])
    targets = np.array([s[-1] for s in windows])
    base = np.concatenate(
        [
            distribution(prefix[i : i + 32], d.model, True, True)[0][:, 0]
            for i in range(0, len(prefix), 32)
        ]
    )
    eligible = np.array([d.content[t] and t not in h for h, t in zip(prefix, targets)])
    results = dict(count=len(prefix), fresh=int(eligible.sum()), scores={})
    for mode in MODES:
        losses = []
        cosines = []
        for p, h, t in zip(base, prefix, targets):
            q = d.heads(h, mode)
            if len(q) == 2:
                cosines.append(float(q[0] @ q[1]))
            prob = d.steer(p, h, q, mode)
            losses.append(float(-np.log2(prob[t])))
        results["scores"][mode] = dict(
            bits=float(np.mean(losses)),
            double=len(cosines),
            collapsed=sum(c > 0.9 for c in cosines),
            fresh_bits=float(np.mean(np.array(losses)[eligible])),
        )
    print(results)
    (ROOT / "held.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
