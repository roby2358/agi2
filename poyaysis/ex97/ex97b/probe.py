"""Measure cue effects while holding the history fixed across conditions."""

import json
import numpy as np
from dual import Dual, HERE, distribution
from streams import split, segments
from paired import PAIRS, ARMS, GATED


def main():
    d = Dual()
    excluded = set(" ".join(s for pair in PAIRS for s in pair).split())
    safe = {i for i, part in enumerate(d.parts) if excluded.isdisjoint(part)}
    windows = [
        ids[j : j + 17]
        for poem in split()[1]
        for ids in segments(d.codec, poem)
        for j in range(len(ids) - 16)
        if safe.issuperset(ids[j : j + 17])
    ]
    rng = np.random.default_rng(9711)
    ids = [
        [0] + windows[i]
        for i in rng.choice(len(windows), min(96, len(windows)), replace=False)
    ]
    base = distribution(np.array(ids), d.model, True, True)[0][:, 0].astype(float)
    out = {"windows": len(ids), "pairs": {}}
    for pair in PAIRS:
        cues = [s.split()[0] for s in pair]
        target = np.array([[d.codec.ids[w] for w in s.split()[1:]] for s in pair])
        ref = base[:, target].sum(-1)
        row = {}
        for name, (indices, passes, mode) in ARMS.items():
            d.abstain = name in GATED
            setup = d.setup([cues[i] for i in indices])
            mass = np.array(
                [
                    d.adjust(p, h, setup, mode, passes)[target].sum(-1)
                    for p, h in zip(base, ids)
                ]
            )
            row[name] = np.log(mass / ref).mean(0).tolist()
        out["pairs"][" ".join(cues)] = row
        d.abstain = True
        anchors = d.setup(cues)[0]
        history = np.array(ids)[:, :-1]
        eligible = d.evidence(anchors, d.desc) & d.content
        skipped = ~eligible[:, history].any(axis=-1)
        out.setdefault("abstentions", {})[" ".join(cues)] = skipped.sum(axis=1).tolist()
    print(len(ids))
    for name in ARMS:
        lift = np.array([r[name] for r in out["pairs"].values()])
        print(
            name,
            lift.round(2).tolist(),
            lift.mean(0).round(3),
            int((lift > 0).all(1).sum()),
        )
    (HERE / "probe.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
