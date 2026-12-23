"""Select windows by agreement with errors from other stories."""

import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex70"))
from engine import GRAM, WIDTHS, extract, np, randomized


def agreement(z, y, w, groups):
    """Compute only one context at a time. groups maps story IDs to positions."""
    if len(groups) < 4:
        return {}
    indices = np.concatenate(list(groups.values()))
    residual = -(z[indices] @ w)
    residual[np.arange(len(indices)), y[indices]] += 1
    total = residual.sum(0)
    values = {}
    start = 0
    for positions in groups.values():
        end = start + len(positions)
        local = residual[start:end]
        other = (total - local.sum(0)) / (len(indices) - len(local))
        values.update(zip(positions, local @ other))
        start = end
    return values


def index_contexts(scan):
    groups = defaultdict(lambda: defaultdict(list))
    for start, (row, s) in zip(scan.start, scan.rows):
        for j in range(1, len(s) - 1):
            groups[int(s[j - 1]), int(s[j])][row].append(int(start + j))
    return groups


def events(scan, meta, z, w):
    groups = index_contexts(scan)
    scores = {}
    result = []
    for window, (_, quarter, _, start) in enumerate(meta):
        for j in range(start + 1, start + 15):
            key = tuple(map(int, scan.ids[j - 1 : j + 1]))
            support = len(groups[key]) - 1
            if support < 3:
                continue
            if key not in scores:
                scores[key] = agreement(z, scan.y, w, groups[key])
            result.append(
                {
                    "window": window,
                    "quarter": quarter,
                    "support": support,
                    "key": list(key),
                    "answer": int(scan.y[j]),
                    "score": float(scores[key][j]),
                    "position": j - start,
                }
            )
    return result


def choose(events, meta, rng):
    rng.shuffle(events)
    choices = []
    taken = set()
    for event in sorted(events, key=lambda e: -e["score"]):
        if event["window"] in taken:
            continue
        choices.append(event)
        taken.add(event["window"])
        if len(choices) == 2:
            return choices
    for i in rng.permutation(len(meta)):
        if int(i) not in taken:
            choices.append(
                {"window": int(i), "quarter": meta[i][1], "support": 0, "key": []}
            )
        if len(choices) == 2:
            return choices
    raise ValueError("Too few windows")


def match(events, selected, rng):
    taken = {e["window"] for e in selected}
    result = []
    for ref in selected:
        by_window = {}
        for e in events:
            if (
                e["window"] in taken
                or e["quarter"] != ref["quarter"]
                or e["key"] == ref["key"]
            ):
                continue
            gap = abs(e["support"] - ref["support"])
            previous = by_window.get(e["window"])
            if previous is None or gap < previous[0]:
                by_window[e["window"]] = (gap, e)
        closest = min(g for g, _ in by_window.values())
        pool = [e for g, e in by_window.values() if g == closest]
        picked = pool[rng.integers(len(pool))]
        result.append(picked)
        taken.add(picked["window"])
    return result


def select_windows(mode, scan, z, w, loss, meta, rng):
    if mode == "uniform":
        return rng.permutation(len(meta))[:2], {}
    if mode == "surprise":
        means = [loss[offset : offset + 15].mean() for _, _, _, offset in meta]
        return np.argsort(means)[-2:], {}
    eligible = events(scan, meta, z, w)
    chosen = choose(eligible, meta, rng)
    matched = match(eligible, chosen, rng)
    return [e["window"] for e in chosen], {
        "chosen": chosen,
        "matched": matched,
        "eligible": len(eligible),
    }


def compile_windows(scan, meta, picks, rnd):
    rows = dict(scan.rows)
    candidates = []
    for n in WIDTHS:
        for i in picks:
            row, q, j, _ = meta[i]
            ids = rows[row][j : j + 16]
            result = extract(GRAM[np.ix_(ids, ids)], n)
            if result is None:
                continue
            err, c = result
            candidates.append(
                {
                    "n": n,
                    "row": row,
                    "quarter": q,
                    "offset": j,
                    "born": rnd,
                    "error": float(err),
                    "coef": c.tolist(),
                    "source": ids.tolist(),
                }
            )
    return candidates


def propose(mode, seed, rnd, scan, z, w, loss, log):
    if mode == "token":
        return [], {}
    if mode == "random":
        return randomized(log["specs"], seed * 100 + rnd), {}
    rng = np.random.default_rng([seed, rnd])
    meta = scan.windows(rng)
    if mode == "matched":
        picks = [e["window"] for e in log["matched"]]
        info = {}
    else:
        picks, info = select_windows(mode, scan, z, w, loss, meta, rng)
    candidates = compile_windows(scan, meta, picks, rnd)
    if mode == "recurring":
        log.update(specs=candidates, matched=info["matched"])
    info.update(windows=len(meta), sources=[list(meta[i][:3]) for i in picks])
    return candidates, info
