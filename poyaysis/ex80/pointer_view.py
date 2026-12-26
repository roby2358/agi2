"""Explore the ex80g pointer on intact Daughter states."""

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def saved(folder, file="results"):
    return json.loads((ROOT / folder / (file + ".json")).read_text())


@lru_cache(maxsize=1)
def basis():
    from ex80g.echo import torch, Daughter, states, factors, project

    m = Daughter.load("../ex76")
    ids = torch.tensor([m.encode(s) for s in saved("ex80g", "histories")[:96]])
    h, _ = states(m, ids)
    l, r = factors(*project(m, h))
    return m, l[:, :24], r[:, :24]


def inspect(text, axis=3):
    if not text or len(text) > 128 or not text.startswith("~"):
        print("+ Use /copy24 ~PROMPT with at most 128 characters including ~.")
        return
    from ex80g.echo import torch, states, project, combine

    m, l, r = basis()
    ids = torch.tensor([m.encode(text)])
    if (ids == 1).any():
        print("+ Unknown character in prompt.")
        return
    h, _ = states(m, ids)
    q, k = project(m, h)
    query = q[:, -1:]
    n = len(text)
    bias = m.W["position.2"][n - 1, :n]
    full = (query @ k.transpose(1, 2)) / 128**0.5 + bias
    terms = (query @ l) * (k @ r) / 128**0.5
    logits = h[:, -1:] @ m.unembed.T + m.W["bias"][n - 1]
    cut = full - terms[:, :, axis - 1][:, None]
    shift = full.logsumexp(2, keepdim=True) - cut.logsumexp(2, keepdim=True)
    for label, s in [
        ("intact", full),
        ("rank 24", terms.sum(-1)[:, None] + bias),
        (f"without axis {axis}", cut),
        ("shares only", cut + shift),
        ("mass only", full - shift),
    ]:
        p, c = combine(ids, logits, s)
        j = int(c[0, 0].argmax())
        p[0, 0, 1] = 0
        best = int(p[0, 0, :].argmax())
        print(
            f"+ {label:<15} source {j} {text[j]!r}  copy {float(c[0,0,j]):.2%}  total {float(c.sum()):.2%}  final {m.vocab[best]!r} {float(p[0,0,best]):.2%}"
        )


def report(command, arg):
    if command == "/copy24":
        inspect(arg)
    elif command == "/axis":
        arg, _, prompt = arg.partition(" ")
        if not arg.isdigit() or not 1 <= int(arg) <= 24:
            print("+ Use /axis 1 through /axis 24, optionally followed by ~PROMPT")
            return True
        data = saved("ex80i")
        i = int(arg) - 1
        row = saved("ex80j")["axes"][i]
        print(
            f"+ Removing axis {i+1} changed {row['position']} positions and {row['character']} characters in 6048 prefixes."
        )
        print(
            f"+ Shares only {row['redistribute']}, mass only {row['mass_only']}. Mean copy mass contribution {row['mass_pp']:+.2f} percentage points."
        )
        if prompt:
            inspect(prompt, i + 1)
        for cue in "也又":
            r = data[cue]
            print(
                f"+ {cue} partner effect {r['mean'][i]:+.4f} logits, positive on {r['positive'][i]}/66 verb pairs"
            )
    elif command == "/probe":
        results = saved("ex80j", "partitions")
        if arg not in results:
            print("+ /probe", " | ".join(results))
            return True
        print("+", *saved("ex80j")["groups"][arg])
        for name, values in zip(("predecessor", "candidate"), results[arg]["effect"]):
            top = sorted(range(24), key=lambda i: -abs(values[i]))[:3]
            print(
                f"+ {name} full {values[-1]:+.3f} logits",
                *[f"axis {i+1} {values[i]:+.3f}" for i in top],
            )
    elif command == "/loops":
        print("+ Terminal loops after replay from 54 established repetitions")
        for name, r in saved("ex80h", "terminal").items():
            g, s = r["greedy"], r["sampled"]
            print(
                f"+ {name:<11} greedy {g['terminal']}/{g['n']} sampled {s['terminal']}/{s['n']}"
            )
    else:
        return False
    return True
