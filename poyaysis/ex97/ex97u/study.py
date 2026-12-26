"""Delayed access, exchange of witnesses and common-noise generation."""

import json
from pathlib import Path
from itertools import combinations
import numpy as np
from memory import PEOPLE, SCENES, LINE, native, apply, encode, codec
from witness import NAMES, OUTSIDE, attention, compile_head, delta

ROOT = Path(__file__).parent
ARMS = ["ending", "once", "repeat", "active", "swapped", "exact"]
CASES = ["immediate", "delay", "long", "stay", "switch"]


def ending(first, who, case, scene="birds"):
    image = " rain on the trees." if scene == "rain" else " birds above the trees."
    prefix = f"years after, the {first} would remember the"
    if case == "immediate":
        return prefix
    if case in ("stay", "switch"):
        return prefix + image + f" the {who} would remember the"
    return (
        prefix
        + image
        + (LINE * 18 if case == "long" else "")
        + " what came back was the"
    )


def assess(head, case, scene):
    verbs, nouns, _ = SCENES[scene]
    target = [codec.ids[w] for w in nouns]
    rows = []
    for people in PEOPLE:
        for first in people:
            who = people[1 - people.index(first)] if case == "switch" else first
            p = native(encode(ending(first, who, case, scene)))
            initial = np.log(p[target[0]] / p[target[1]])
            for keys in (people, people[::-1]):
                start, now = attention(head, [first, who], keys)
                weights = np.array(
                    [
                        np.zeros(2),
                        start if case == "immediate" else np.zeros(2),
                        start,
                        now,
                        now[::-1],
                        np.array(keys) == who,
                    ]
                )
                odds = []
                for actions in (verbs, verbs[::-1]):
                    ordered = actions if keys[0] == who else actions[::-1]
                    effect = delta(np.array([1.0, 0.0]), ordered)[target]
                    other = delta(np.array([0.0, 1.0]), ordered)[target]
                    z = weights @ np.stack([effect, other])
                    odds.append(initial + z[:, 0] - z[:, 1])
                rows.append(odds)
    a, b = np.array(rows).transpose(1, 0, 2)
    return dict(
        n=len(a),
        shift=(a - b).mean(0).tolist(),
        reversals=((a > 0) & (b < 0)).sum(0).tolist(),
    )


def probe(head, names):
    rows = np.array(
        [attention(head, pair, pair).diagonal() for pair in combinations(names, 2)]
    )
    return dict(
        rows=rows.size,
        mean=rows.mean(),
        max_error=np.max(abs(rows - 0.95)),
        correct=int((rows > 0.5).sum()),
    )


def generate(head):
    keys = PEOPLE[0]
    h0 = encode(ending(keys[0], keys[0], "delay"))
    weights = attention(head, keys[:1], keys)[0]
    p = native(h0)
    draws = []
    for verbs in [("heard", "saw"), ("saw", "heard")]:
        q = apply(p, delta(weights, verbs))
        samples = []
        for seed in range(972400, 972416):
            h = h0.copy()
            rng = np.random.default_rng(seed)
            for j in range(24):
                probs = native(h) if j else q
                h.append(
                    int(
                        np.argmax(
                            np.log(np.maximum(1e-100, probs)) + rng.gumbel(size=len(q))
                        )
                    )
                )
            samples.append(
                dict(first=codec.labels[h[len(h0)]], text=codec.decode(h[len(h0) :]))
            )
        draws.append(samples)
    return dict(
        changed=sum(a["first"] != b["first"] for a, b in zip(*draws)),
        heard=draws[0],
        saw=draws[1],
    )


def main():
    head = compile_head()
    r = dict(
        rank=head[0].shape[1],
        known=probe(head, NAMES),
        outside=probe(head, OUTSIDE),
        ambiguous=attention(head, ["mother"], ["mother", "mother"]).tolist(),
        arms=ARMS,
        panels={s: {c: assess(head, c, s) for c in CASES} for s in SCENES},
        draws=generate(head),
    )
    (ROOT / "results.json").write_text(
        json.dumps(r, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n"
    )
    print(
        r["rank"], r["known"], r["outside"], r["panels"]["birds"], r["draws"]["changed"]
    )


if __name__ == "__main__":
    main()
