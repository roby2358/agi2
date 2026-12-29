"""Condition the null on the two lexical parts of speech. Retain contexts for reading."""

from collections import Counter, defaultdict
import json
import numpy as np
from corpus import split, poems
from study import ci
from .survey import material, sense, link, ROOT, NAMES


def run():
    titles = [a for a, b in poems()]
    parts = split()
    inventory = []
    counts = Counter()
    for rows in parts:
        for g, i, p in rows:
            x = material(p)
            flat = sum(p, [])
            for start in range(0, len(x) - 7, 32):
                block = x[start : start + 32]
                bins = defaultdict(list)
                for a, (j, w, l) in enumerate(block):
                    for k, z, h in block[a + 1 :]:
                        if h == l:
                            continue
                        typ = sense(w).pos(), sense(z).pos()
                        pair = tuple(sorted((l, h)))
                        rel = link(w, z)
                        bins[typ].append((j, k, pair, rel))
                        if k - j <= 4 and rel[-1]:
                            counts[pair] += 1
                inventory.append((g, i, flat, bins))
    most = set(k for k, v in counts.most_common(10))
    cases = []
    out = {}
    for drop in [False, True]:
        tally = defaultdict(lambda: np.zeros((len(NAMES), 3)))
        for g, i, flat, bins in inventory:
            for typ, rows in bins.items():
                if drop:
                    rows = [r for r in rows if r[2] not in most]
                if not rows:
                    continue
                near = [r for r in rows if r[1] - r[0] <= 4]
                if not near:
                    continue
                totals = np.sum([r[3] for r in near], axis=0)
                expected = len(near) * np.mean([r[3] for r in rows], axis=0)
                tally[g] += np.column_stack(
                    (totals, expected, np.full(len(NAMES), len(near)))
                )
                if not drop:
                    for j, k, pair, rel in near:
                        if rel[4]:
                            cases.append(
                                dict(
                                    poem=i,
                                    title=titles[i],
                                    position=j,
                                    pair=pair,
                                    before=" ".join(flat[max(0, j - 16) : j]),
                                    span=" ".join(flat[j : k + 1]),
                                    after=" ".join(flat[k + 1 : k + 41]),
                                )
                            )
        arr = np.array(list(tally.values()))
        out[str(drop)] = {
            k: dict(
                total=arr[:, j].sum(0).round(3).tolist(),
                effect=ci((arr[:, j, 0] - arr[:, j, 1]) / arr[:, j, 2]),
            )
            for j, k in enumerate(NAMES)
        }
        print(drop, out[str(drop)]["opposite"], out[str(drop)]["specific"])
    out["excluded"] = sorted(most)
    cases.sort(key=lambda x: (x["poem"], x["position"]))
    (ROOT / "contrast.json").write_text(json.dumps(out, indent=2) + "\n")
    (ROOT / "contexts.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    run()
