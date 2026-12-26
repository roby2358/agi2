"""Withdraw a copy vote only while its relationship is repeating."""

import json, sys, multiprocessing
from pathlib import Path
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ex97e"))
from bridge import Whitman, compile_maps, split, replace, cases
from model import forward, split_scores, WIDE, T, distribution

ARMS = ("future", "retire", "off", "block")


def engine():
    e = Whitman()
    e.model = replace(e.model, compile_maps(e, split()[0])[0]["future"])
    return e


def period(seq, cycles=3, minimum=0):
    for p in range(1, 9):
        n = max(cycles * p, minimum)
        if len(seq) >= n and seq[-n:-p] == seq[-n + p :]:
            return p
    return 0


def predict(e, h, arm):
    ids = np.array(h[-T:])
    m = e.model
    x = forward(ids[None, :], m)[0]
    scores = (x[:, -1:] @ m["read"] + m["bias"])[0, 0]
    scores[0] = -np.inf
    copy = split_scores(x, *m["pointer"], WIDE)[0, -1] - 8.0
    copy[ids == 0] = -np.inf
    p = period(h)
    if arm == "off":
        copy[:] = -np.inf
    if p and arm in ("retire", "block"):
        candidate = h[-p]
        copy[ids == candidate] = -np.inf
        if arm == "block":
            scores[candidate] = -np.inf
    joint = softmax(np.concatenate([scores, copy]))
    prob = joint[: len(scores)].copy()
    np.add.at(prob, ids, joint[len(scores) :])
    return prob


def metrics(s):
    runs = []
    for end in range(1, len(s) + 1):
        p = period(s[:end], 4, 16)
        if p:
            runs.append((end, p))
    covered = set()
    for end, p in runs:
        covered.update(range(end - max(4 * p, 16), end))
    seen = {}
    reuse = 0
    for i in range(len(s) - 2):
        if any(j in covered for j in range(i, i + 3)):
            continue
        key = tuple(s[i : i + 3])
        if i - seen.setdefault(key, i) >= 4:
            reuse += 1
    terminal = bool(runs and runs[-1][0] == len(s))
    reentry = False
    if runs and terminal:
        end, p = runs[0]
        reentry = any(s[i] != s[i - p] for i in range(end, len(s)))
    wide = any(
        s[-max(16, 4 * p) : -p] == s[-max(16, 4 * p) + p :]
        for p in range(1, min(32, len(s) // 4) + 1)
        if len(s) >= 16
    )
    distinct = len(set(zip(s, s[1:], s[2:])))
    return dict(
        wide=wide,
        distinct=distinct,
        cross=bool(runs),
        terminal=terminal,
        reentry=reentry,
        reuse=reuse,
    )


def generate(e, start, seed, length, arms=ARMS):
    rng = np.random.default_rng(seed)
    histories = {a: list(start) for a in arms}
    fired = {a: 0 for a in arms}
    for step in range(length):
        noise = rng.gumbel(size=len(e.content)) if seed is not None else 0
        cache = {}
        for a, h in histories.items():
            p = period(h)
            if p:
                fired[a] += 1
            key = (tuple(h[-T:]), a if p or a == "off" else "future")
            if key not in cache:
                prob = predict(e, h, a)
                logs = np.full(len(prob), -np.inf)
                np.log(prob, out=logs, where=prob > 0)
                cache[key] = int(np.argmax(logs + noise))
            h.append(cache[key])
    return {
        a: dict(
            **metrics(h[len(start) :]),
            eligible=fired[a],
            sample=e.codec.decode(h[len(start) :]),
        )
        for a, h in histories.items()
    }


def init():
    global e
    e = engine()


def trial(task):
    panel, text, seed = task
    start = e.prompt(text)
    if panel == "refrain":
        start = [0] + start[1:] * 3
    return dict(
        panel=panel,
        prompt=e.codec.decode(start),
        seed=seed,
        arms=generate(e, start, seed, 128),
    )


def main():
    tasks = []
    for panel, prompts in [
        ("ordinary", [t for _, t, _ in cases()]),
        (
            "refrain",
            ["i", "the", "sea", "sing", "i see", "the sea", "i hear", "o my soul"],
        ),
    ]:
        for i, text in enumerate(prompts):
            for j in range(9):
                tasks.append(
                    (
                        panel,
                        text,
                        (
                            None
                            if not j
                            else 976000 + 1000 * (panel == "refrain") + i * 10 + j
                        ),
                    )
                )
    with multiprocessing.get_context("spawn").Pool(8, initializer=init) as pool:
        rows = pool.map(trial, tasks, chunksize=2)
    out = {}
    for panel in ["ordinary", "refrain"]:
        for kind in ["greedy", "sampled"]:
            group = [
                r
                for r in rows
                if r["panel"] == panel and (r["seed"] is None) == (kind == "greedy")
            ]
            summary = {}
            for a in ARMS:
                stats = [r["arms"][a] for r in group]
                summary[a] = dict(
                    n=len(group),
                    changed=sum(
                        s["sample"] != r["arms"]["future"]["sample"]
                        for s, r in zip(stats, group)
                    ),
                    **{
                        k: sum(s[k] for s in stats)
                        for k in [
                            "cross",
                            "terminal",
                            "reentry",
                            "reuse",
                            "eligible",
                            "wide",
                            "distinct",
                        ]
                    },
                )
            out[panel + "_" + kind] = summary
            print(panel, kind, summary)
    for name, data in [
        ("results", out),
        (
            "samples",
            [
                r
                for r in rows
                if r["seed"] is None
                or r["arms"]["future"]["sample"] != r["arms"]["retire"]["sample"]
            ],
        ),
    ]:
        (ROOT / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
