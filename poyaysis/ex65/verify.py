"""Audit cross-story matches for repeated text, and check implicit cosines."""

import json
from itertools import combinations

import numpy as np
from run import HERE, data, extract, spans


def check_kernel():
    rng = np.random.default_rng(65)
    pair = rng.normal(size=(2, 16, 3))
    pair /= np.linalg.norm(pair, axis=-1, keepdims=True)
    pair[1] = pair[0, ::-1]
    deviations = []
    for n in range(1, 6):
        a, b = pair
        projections = []
        coeff = []
        for h in pair:
            z = h[: 17 - n]
            for j in range(1, n):
                z = np.einsum("ij,ik->ijk", z, h[j : j + 17 - n]).reshape(len(z), -1)
            _, c = extract(h @ h.T, n)
            coeff.append(c)
            v = z.T @ c
            p = v @ v.T
            projections.append(p / np.linalg.norm(p))
        cross = coeff[0].T @ spans(a @ b.T, n) @ coeff[1]
        cosine = (cross**2).sum() / np.sqrt(np.prod(cross.shape))
        deviations.append(float(abs(cosine - np.sum(projections[0] * projections[1]))))
    assert max(deviations) < 1e-8
    return deviations


def audit_run(tok, x, stories, seed, run):
    rng = np.random.default_rng(590)
    group_rng = np.random.default_rng(seed)
    group = stories if seed is None else [group_rng.permutation(s) for s in stories]
    windows = [
        s[j : j + 16]
        for s in group
        for a in np.array_split(np.arange(len(s)), 4)
        for j in [rng.integers(a[0], a[-1] - 14)]
    ]
    widths = []
    longest = np.zeros(len(windows), int)
    for r in run["widths"]:
        n = r["width"]
        different = disjoint = outside = 0
        example = None
        members = [v for g in r["recurrent_groups"] for v in g]
        assert len(members) == len(set(members)) == r["covered"]
        assert len(r["recurrent_groups"]) == r["repeated"] == r["thresholds"]["0.9"]
        assert len({i // 4 for i in members}) == r["stories"]
        features = {}
        for i in members:
            w = windows[i]
            v = x[w]
            err, c = extract(v @ v.T, n)
            grams = {tuple(w[k : k + n]) for k in range(17 - n)}
            features[i] = (v, c, err, grams)
        pairs = 0
        for g in r["recurrent_groups"]:
            assert len({i // 4 for i in g}) >= 2
            longest[g] = n
            varied = unique = late = False
            for i, j in combinations(g, 2):
                a, ca, ea, ga = features[i]
                b, cb, eb, gb = features[j]
                m = ca.T @ spans(a @ b.T, n) @ cb
                cosine = float((m * m).sum() / np.sqrt(np.prod(m.shape)))
                assert 0.9 - 1e-7 <= cosine <= 1 + 1e-7
                pairs += 1
                if i // 4 == j // 4 or np.array_equal(windows[i], windows[j]):
                    continue
                varied = True
                overlap = len(ga & gb)
                unique |= overlap == 0
                late |= i % 4 != 0 and j % 4 != 0
                if seed is None and (
                    example is None
                    or (overlap, max(ea, eb))
                    < (example["shared"], max(example["errors"]))
                ):
                    example = {
                        "shared": overlap,
                        "cosine": cosine,
                        "errors": [ea, eb],
                        "windows": [i, j],
                        "texts": [tok.decode(windows[k].tolist()) for k in (i, j)],
                    }
            different += varied
            disjoint += unique
            outside += late
        widths.append(
            {
                "different": different,
                "no_common_span": disjoint,
                "distinct_both_after_first_quarter": outside,
                "first_quarter_windows": sum(v % 4 == 0 for v in members),
                "pairs_checked": pairs,
                "recurrent_median_error": float(
                    np.median([v[2] for v in features.values()])
                )
                if members
                else None,
                "example": example,
            }
        )
    assert longest.tolist() == run["selected"]
    assert np.bincount(longest, minlength=6).tolist() == run["longest"]
    return widths


def audit():
    tok, x, parts, rows = data()
    results = json.loads((HERE / "results.json").read_text())
    assert rows["discovery"] + rows["fit"] == results["rows"]
    assert len(set(results["rows"])) == 5000
    stories = parts[0] + parts[1]
    assert sum(map(len, stories)) == 1044849
    report = {"explicit_cosine_errors": check_kernel(), "controls": {}}
    for seed in (None, 610, 611, 612):
        name = str(seed or "intact")
        widths = audit_run(tok, x, stories, seed, results["runs"][name])
        if seed is None:
            report["widths"] = widths
        else:
            report["controls"][name] = widths
        print(name, "verified", sum(w["pairs_checked"] for w in widths), "pairs")
    (HERE / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    audit()
