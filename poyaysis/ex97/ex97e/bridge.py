"""Compile a directed, norm-preserving semantic write from corpus pairs."""

import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ex97d"))
from residual import Whitman, SEM, words
from panels import windows, cases, PROMPTS, Style
from streams import split, segments
from themes import PAIRS, contexts, probe
from model import distribution


def polar(c):
    keep = np.ones(128, bool)
    keep[SEM] = False
    u, s, v = np.linalg.svd(c[:, keep], full_matrices=False)
    out = np.zeros_like(c)
    out[:, keep] = u @ v
    return out


def compile_maps(e, train):
    r = e.model["read"].T.astype(float)
    r -= r[e.content].mean(0)
    cross = np.zeros((24, 128))
    count = 0
    for poem in train:
        for seq in segments(e.codec, poem):
            ids = np.array(seq, int)
            for d in range(2, min(len(ids), 17)):
                a, b = ids[:-d], ids[d:]
                ok = e.content[a] & e.content[b]
                cross += e.desc[a[ok]].T @ r[b[ok]] / d
                count += int(ok.sum())
    future = polar(cross)
    same = polar(e.desc[e.content].T @ r[e.content])
    shuffled = future[np.random.default_rng(975).permutation(24)]
    I = np.eye(128)[SEM]

    def mix(w):
        return np.sqrt(63 / 64) * I + w / 8

    return (
        dict(
            D=I, future=mix(future), shuffle=mix(shuffled), same=mix(same), full=future
        ),
        count,
    )


def replace(model, w):
    shared = model["0"].copy()
    shared[2, 1, SEM, :] = shared[2, 1, SEM, SEM] @ w
    return {**model, "0": shared}


def panel(e, style, neutral):
    rows = []
    for seed, text, pair in cases():
        if neutral:
            text = PROMPTS[(seed - 9700) % 4]
        _, sample, _ = e.write(text, "off", seed, 96)
        ws = words(sample)
        hits = [] if neutral else [sorted(set(ws) & set(s.split()[1:])) for s in pair]
        rows.append(dict(seed=seed, prompt=text, sample=sample, hits=hits))
    report = style.report([r["sample"] for r in rows])
    return dict(
        gap=report["cosine"] - report["shuffled_mean"],
        both=sum(bool(r["hits"]) and all(r["hits"]) for r in rows),
        rows=rows,
    )


def main():
    e = Whitman()
    original = e.model
    train, held = split()
    arms, count = compile_maps(e, train)
    base = contexts(e.codec, held)
    groups, h, t = map(np.array, zip(*windows(e, held)))
    fresh = np.array([e.content[i] and i not in row for i, row in zip(t, h)])
    out = dict(
        pairs=count,
        contexts=len(base),
        windows=len(t),
        fresh=int(fresh.sum()),
        themes=PAIRS,
        arms={},
    )
    for name, w in arms.items():
        model = replace(original, w)
        if name == "D":
            np.testing.assert_array_equal(model["0"], original["0"])
        p = distribution(h, model, True, True)[0][:, 0]
        loss = -np.log2(p[np.arange(len(t)), t].astype(float))
        if name == "D":
            baseline = loss
        effects = np.array([probe(e.codec, model, base, pair)[0] for pair in PAIRS])
        row = dict(cue=effects.mean(0).tolist(), by_pair=effects.tolist())
        for key, mask in [("all", np.ones(len(t), bool)), ("fresh", fresh)]:
            _, idx = np.unique(groups[mask], return_inverse=True)
            n = np.bincount(idx)
            diff = np.bincount(idx, weights=(loss - baseline)[mask])
            draw = np.random.default_rng(975).integers(len(n), size=(4000, len(n)))
            row[key] = dict(
                bits=loss[mask].mean(),
                ci=np.quantile(
                    diff[draw].sum(1) / n[draw].sum(1), [0.025, 0.975]
                ).tolist(),
            )
        out["arms"][name] = row
        print(name, row["cue"], row["all"], row["fresh"], flush=True)
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    style = Style(train)
    panels = {}
    for name in ["D", "future", "shuffle"]:
        e.model = replace(original, arms[name])
        panels[name] = dict(
            neutral=panel(e, style, True), paired=panel(e, style, False)
        )
        print(
            name,
            panels[name]["neutral"]["gap"],
            panels[name]["paired"]["both"],
            flush=True,
        )
    (ROOT / "samples.json").write_text(json.dumps(panels, indent=2) + "\n")


if __name__ == "__main__":
    main()
