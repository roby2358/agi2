"""Inspect isolated characters and sample coupled continuations without training."""

import json
from pathlib import Path
import torch
from experiment import DEPTH


def nearest(x):
    u = torch.nn.functional.normalize(x, dim=-1)
    return (u @ u.T).fill_diagonal_(-torch.inf).argmax(1)


def neighborhoods(model, vocab):
    groups = json.loads(Path("../ex80/categories.json").read_text())
    labels = {c: k for k, chars in groups.items() for c in chars}
    x = model.w["embed"]
    initial = nearest(x)
    result = {}
    for n in range(33):
        if n == 0 or n in DEPTH:
            other = nearest(x)
            same = sum(labels[c] == labels[vocab[j]] for c, j in zip(vocab, other))
            result[n] = dict(
                retained=float((initial == other).double().mean()),
                category=same / len(vocab),
            )
        x = model.block(x.unsqueeze(1))[:, 0]
    return result


def metrics(tokens, vocab):
    rows = tokens.tolist()
    distinct = [len(set(zip(r, r[1:]))) for r in rows]
    return dict(
        unique=len(set(tokens.flatten().tolist())),
        distinct2=sum(distinct) / (len(rows) * (tokens.size(1) - 1)),
        repeat=float((tokens[:, 1:] == tokens[:, :-1]).double().mean()),
        sample="".join(vocab[i] for i in rows[0]),
    )


def sample(model, old, ids, vocab):
    generated = {}
    g = torch.Generator().manual_seed(90004)
    noise = (
        -torch.rand(32, len(ids), 384, dtype=torch.double, generator=g)
        .log()
        .neg()
        .log()
    )
    for n in (0, *DEPTH):
        prefix = ids.clone()
        for draw in noise:
            p = (old(prefix)[0] if n == 0 else model(prefix, n))[:, -1]
            score = p.log() / 0.85 + draw
            score[:, 1] = -torch.inf
            prefix = torch.cat([prefix, score.argmax(-1, keepdim=True)], 1)
        generated[str(n) if n else "ex88"] = metrics(prefix[:, ids.size(1) :], vocab)
        print(n, generated[str(n) if n else "ex88"], flush=True)
    return generated


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    old = torch.jit.load("../ex88/build/loop.pt")
    model = torch.jit.load("build/structural.pt")
    vocab = json.loads(Path("build/vocab.json").read_text())
    import numpy as np

    ids = torch.tensor(np.load("build/floor90000.npy")[:16, :7])
    data = dict(
        neighbors=neighborhoods(model, vocab),
        opening="".join(vocab[i] for i in ids[0]),
        generation=sample(model, old, ids, vocab),
    )
    Path("dynamics.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
