"""Evaluate ex106g–p without exposing held-out answers to the heads."""

import importlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ex107"))
from recognize import BANDS, model
from bank import CACHE

STUDIES = ["ex106" + s for s in "ghijklmnop"]


def load():
    terms, e, t = model()
    with np.load(ROOT / "ex106b/heads.npz") as source:
        w = source["w256"]
        np.testing.assert_array_equal(source["e256"], e)
    with np.load(CACHE) as cache:
        np.testing.assert_array_equal(cache["terms"], terms)
        bank = dict(
            E=e,
            T=t,
            W=w,
            heads=e @ t @ e.T,
            terms=cache["terms"],
            train=cache["train"],
            content=cache["content"],
        )
        rows = cache["held"]
    return bank, rows


def prepare(bank, x):
    # One exact mean of all active ex106b head votes, without the no-repeat mask.
    if x.shape[1] != 24:
        raise ValueError("These studies require 24-word calls")
    base = np.zeros((len(x), len(bank["terms"])))
    for head, (lo, hi) in zip(bank["heads"], BANDS, strict=True):
        positions = x[:, max(0, x.shape[1] - hi) : x.shape[1] - lo + 1]
        for i in range(positions.shape[1]):
            base += head[positions[:, i]] / (len(BANDS) * positions.shape[1])
    bank = dict(bank, x=x, base=base)
    for arr in bank.values():
        arr.flags.writeable = False
    return bank


def rank_metrics(raw, y, content):
    if raw.shape != (len(y), len(content)) or not np.isfinite(raw[:, 1:]).all():
        raise ValueError("Expected finite known-token logits")
    logits = raw[:, 1:]
    correct = logits[np.arange(len(y)), y - 1]
    # Midrank for ties, fractional credit at retrieval cutoffs.
    greater = (logits > correct[:, None]).sum(1)
    ties = (logits == correct[:, None]).sum(1)
    bits = (logsumexp(logits, axis=1) - correct) / np.log(2)
    return dict(
        bits=bits,
        mrr=1 / (1 + greater + (ties - 1) / 2),
        top1=(greater == 0) / ties,
        top32=np.clip((32 - greater) / ties, 0, 1),
    )


def evaluate(raw, y, content, repeat, baseline):
    metrics = rank_metrics(raw, y, content)
    groups = dict(
        all=np.ones(len(y), bool),
        content=content[y],
        repeated=repeat,
        new_content=~repeat & content[y],
    )
    report = {}
    for k, mask in groups.items():
        entry = dict(n=int(mask.sum()))
        for key, v in metrics.items():
            delta = v[mask] - baseline[key][mask]
            entry[key] = dict(
                mean=float(v[mask].mean()),
                change=float(delta.mean()),
                se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
            )
        report[k] = entry
    return report


def run(name):
    if name not in STUDIES:
        raise ValueError(name)
    bank, held = load()
    selected = held[held[:, 24] != 0][:4000]
    x, y = selected[:, :24], selected[:, 24]
    bank = prepare(bank, x)
    repeat = (x == y[:, None]).any(1)
    baseline = rank_metrics(bank["base"], y, bank["content"])
    report = {}

    def record(label, raw):
        r = evaluate(raw, y, bank["content"], repeat, baseline)
        r["examples"] = [
            dict(
                call=" ".join(bank["terms"][a]),
                actual=str(bank["terms"][b]),
                top=bank["terms"][np.argsort(-v[1:], kind="stable")[:10] + 1].tolist(),
            )
            for a, b, v in zip(x[:5], y[:5], raw[:5])
        ]
        report[label] = r
        print(
            label,
            *(
                round(r[k][m]["mean"], 5)
                for k, m in [
                    ("all", "bits"),
                    ("all", "mrr"),
                    ("all", "top1"),
                    ("all", "top32"),
                    ("content", "top32"),
                    ("new_content", "top32"),
                ]
            ),
            flush=True,
        )

    print("method bits mrr top1 top32 content32 new_content32")
    record("baseline", bank["base"])
    for label, raw in importlib.import_module(name + ".study").variants(bank):
        if label in report:
            raise ValueError(label)
        record(label, raw)
        del raw
    (ROOT / name / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def chat(name):
    bank, _ = load()
    ids = {w: i for i, w in enumerate(bank["terms"])}
    variants = importlib.import_module(name + ".study").variants
    print("+", name, "· enter 24 words or /help")

    def show(key, raw):
        ids = np.argsort(-raw[0, 1:], kind="stable")[:10] + 1
        print("+", key, *bank["terms"][ids])

    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if line == "/exit":
            break
        x = [ids.get(w, 0) for w in line.split()]
        if len(x) != 24 or line.startswith("/"):
            print(
                "+ Supply 24 words without punctuation. Shows the ten highest scores. /exit"
            )
            continue
        if 0 in x:
            print("+ Unknowns map to <unk>.")
        local = prepare(bank, np.array([x], np.int16))
        show("baseline", local["base"])
        for key, raw in variants(local):
            show(key, raw)


if __name__ == "__main__":
    run(sys.argv[1])
