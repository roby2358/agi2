import json
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

from landscape import ROOT, collect, decide, make

sys.path.insert(0, str(ROOT / "ex08"))
import numpy as np
from intertwining import gram, mapped


def fit_path(links):
    # Two coordinates per pair: the local hub and the candidate.
    # Every matching predicate points at the hub, with a reverse operator too.
    f = np.eye(2)
    for link in links:
        x = np.array(
            [[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]] * len(link["support"])
        )
        hub = np.eye(2)[:1]
        f = mapped(hub, hub, gram(x, x)) @ f
    return float(f[1, 1])


def score(rows, c):
    top = decide(rows)
    target = set(c["truth"])
    got = set(top)
    return dict(
        exact=int(got == target),
        hit3=int(bool(target & {x[1] for x in rows[:3]})),
        abstain=int(not got),
        tie=int(len(top) > 1),
        wrong_strong=int(len(top) == 1 and rows[0][0] >= 0.75 and not got & target),
        sources=len(set(c["valid"]) & {name for row in rows for name in row[3]}),
        answers=len(rows),
        support=round(rows[0][0], 6) if rows else 0,
    )


def reference():
    records = []
    for seed in range(30):
        s, cases = make(64, seed, width=8, shortcuts=0)
        complete = s.routes(6, None)
        for beam in [1, 3, 8]:
            approx = s.routes(6, beam)
            for case in cases:

                def valid(r):
                    return {x[1] for x in collect(r, case["facts"])[:3]} & set(
                        case["truth"]
                    )

                target = valid(complete)
                records.append(
                    [seed, case["kind"], beam, len(valid(approx) & target), len(target)]
                )
        del complete
    return records


def random_rows(c, rng):
    names = sorted(c["facts"])
    rng.shuffle(names)
    return [(1 / (j + 1), c["facts"][x], [x], [x]) for j, x in enumerate(names)]


def run():
    Path("results").mkdir(exist_ok=True)
    ref = reference()
    print(
        "reference",
        [
            (
                k,
                sum(r[3] for r in ref if r[2] == k),
                sum(r[4] for r in ref if r[2] == k),
            )
            for k in (1, 3, 8)
        ],
        flush=True,
    )
    Path("results/reference.json").write_text(json.dumps(ref) + "\n")
    traces = {}
    configs = dict(
        base={},
        smaller=dict(width=10),
        partial=dict(overlap=0.65),
        noisy=dict(noise=0.3),
        ring=dict(shortcuts=0),
        twins=dict(twins=True),
    )
    for size in (1000, 3000):
        records = []
        for setting, kw in configs.items():
            for seed in range(30):
                begin = time.perf_counter()
                s, cases = make(size, seed, **kw)
                built = time.perf_counter()
                routes = s.routes()
                retrieved = time.perf_counter()
                ranked = collect(routes, cases[2]["facts"])
                explanations = [s.explain(entry[2]) for entry in ranked[:3]]
                explained = time.perf_counter()
                fits = [fit_path(path) for path in explanations]
                end = time.perf_counter()
                if setting == "base":
                    outcome = "hit" if score(ranked, cases[2])["exact"] else "miss"
                    if size == 3000 and outcome not in traces:
                        c = cases[2]
                        traces[outcome] = dict(
                            seed=seed,
                            case=c,
                            ranked=ranked,
                            evidence=explanations,
                            fit=fits,
                            pruned={
                                name: routes["pruned"].get(name) for name in c["valid"]
                            },
                        )
                methods = {"six": routes}
                if setting == "base":
                    for name, h, k, weak in [
                        ("nearest", 1, 3, False),
                        ("three", 3, 3, False),
                        ("narrow", 6, 1, False),
                        ("wide", 6, 6, False),
                        ("weak", 6, 3, True),
                    ]:
                        methods[name] = s.routes(h, k, weak)
                for c in cases:
                    rankings = {
                        key: collect(m, c["facts"]) for key, m in methods.items()
                    }
                    if setting == "base":
                        short = rankings["three"]
                        margin = (
                            short[0][0] - (short[1][0] if len(short) > 1 else 0)
                            if short
                            else 0
                        )
                        rankings["adaptive"] = (
                            short if margin > 0.25 else rankings["wide"]
                        )
                        rankings["random"] = random_rows(c, random.Random(seed))
                        rankings["oracle"] = [
                            (1, c["facts"][name], [name], [name]) for name in c["valid"]
                        ]
                    stats = {name: score(r, c) for name, r in rankings.items()}
                    records.append(
                        dict(
                            setting=setting,
                            seed=seed,
                            case=c["kind"],
                            distance=c["distance"],
                            stats=stats,
                            timings_ms=[
                                round(1000 * (b - a), 4)
                                for a, b in zip(
                                    [begin, built, retrieved, explained],
                                    [built, retrieved, explained, end],
                                )
                            ]
                            if c["kind"] == "far"
                            else None,
                            expanded=routes["expanded"],
                            reached=len(routes["endpoints"]),
                        )
                    )
            print(size, setting, flush=True)
        tracemalloc.start()
        ss, cc = make(size, 1)
        ss.routes()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        p = Path(f"results/{size}.jsonl")
        p.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records)
        )
        rows = [r for r in records if r["setting"] == "base" and r["timings_ms"]]
        times = sorted(sum(r["timings_ms"][1:]) for r in rows)
        summary = dict(
            peak_bytes=peak,
            median_ms=statistics.median(times),
            p95_ms=times[28],
            mean_stages_ms=list(
                map(statistics.mean, zip(*(r["timings_ms"] for r in rows)))
            ),
        )
        for key in configs:
            group = [
                r
                for r in records
                if r["setting"] == key and r["case"] in ("near", "middle", "far", "tie")
            ]
            summary[key] = {
                m: dict(
                    Counter(
                        k
                        for row in group
                        for k, v in row["stats"][m].items()
                        if k in ("exact", "abstain", "hit3", "wrong_strong", "tie")
                        and v
                    )
                )
                for m in group[0]["stats"]
            }
        summary["distances"] = {
            d: [
                sum(
                    r["stats"]["six"]["exact"]
                    for r in records
                    if r["setting"] == "base"
                    and r["distance"] == d
                    and r["case"] in ("near", "middle", "far")
                ),
                sum(
                    1
                    for r in records
                    if r["setting"] == "base"
                    and r["distance"] == d
                    and r["case"] in ("near", "middle", "far")
                ),
            ]
            for d in range(1, 7)
        }
        print(summary, flush=True)
        Path(f"results/summary{size}.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
    Path("results/traces.json").write_text(json.dumps(traces, indent=2) + "\n")


if __name__ == "__main__":
    run()
