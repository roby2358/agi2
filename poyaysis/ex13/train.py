"""Matched ring and region trials. Run from this directory."""

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex05"))
from trained_gpt import GPTConfig, TrainedPRNGGPT

t.set_num_threads(1)
OUT = Path("results")
CACHE = Path(os.getenv("EX13_CACHE", "/tmp/ex13"))
CACHE.mkdir(exist_ok=True, parents=True)
STEPS = [0, 100, 500, 1000, 3000, 10000]


def model():
    return TrainedPRNGGPT(GPTConfig(vocab_size=72, max_seq_len=4))


def world(seed, kind):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.permutation(32), 32 + rng.permutation(32)])
    i = np.arange(32)
    order = rng.permutation(32)
    pair = rng.permutation(32) if kind == "D" else i.copy()
    graph = np.array([[(i + 1) % 32, (-i) % 32]] * 2)
    if kind in "BC":
        for j in rng.permutation(64)[: 3 if kind == "B" else 13]:
            graph[1].flat[j] = (graph[1].flat[j] + rng.integers(1, 32)) % 32
    if kind == "E":
        # Four roles per region, internal cycle and cross-region role links.
        order = (4 * rng.permutation(8)[:, None] + np.arange(4)).flatten()
        graph[:] = [4 * (i // 4) + (i + 1) % 4, (i + 4) % 32]
        for region in range(8):
            graph[1, 1, 4 * region + region % 4] = (4 * region + 9 + region % 4) % 32
    table = np.zeros((64, 4), int)
    for b in range(2):
        table[ids[b]] = np.stack(
            [
                ids[b, graph[b, 0]],
                ids[b, graph[b, 1]],
                ids[b],
                ids[1 - b, pair if b == 0 else pair.argsort()],
            ],
            1,
        )
    splits = [np.r_[ids[0, o], ids[1, pair[o]]] for o in np.split(order, [20, 24])]
    return ids, graph, pair, splits, t.tensor(table)


def prompts(src, op, gen, clean=None):
    n = len(src)
    pos = t.randint(2, (n,), generator=gen)
    x = t.randint(64, (n, 4), generator=gen)
    mask = t.rand(n, generator=gen) < 0.5 if clean is None else t.full((n,), clean)
    x[mask, :2] = 70
    x[t.arange(n), pos] = src
    x[:, 2] = 64 + op
    x[:, 3] = 68 + pos
    return x


def evaluate(net, key, step, ids, graph, pair, splits, table, history):
    metrics = {"update": step}
    with t.no_grad():
        v = t.Generator().manual_seed(123)
        for name, a, r in [
            ("step", range(64), 0),
            ("reflect", range(64), 1),
            ("identity", range(64), 2),
            ("train", splits[0], 3),
            ("val", splits[1], 3),
        ]:
            a = t.tensor(list(a)).repeat(8)
            target = table[a, r]
            logits = net(prompts(a, r, v))[:, -1]
            metrics[name] = (logits.argmax(1) == target).float().mean().item()
            if name == "val":
                metrics["loss"] = t.nn.functional.cross_entropy(logits, target).item()
    history.append(metrics)
    (OUT / f"{key}.json").write_text(
        json.dumps(
            {
                "ids": ids.tolist(),
                "graph": graph.tolist(),
                "pair": pair.tolist(),
                "splits": [a.tolist() for a in splits],
                "history": history,
            }
        )
    )


def run(job):
    seed, kind = job
    key = kind + str(seed)
    start = time.time()
    ids, graph, pair, splits, table = world(seed, kind)
    t.manual_seed(seed)
    net = model()
    opt = t.optim.AdamW(net.parameters(), lr=0.0003, fused=True)
    g = t.Generator().manual_seed(100 + seed)
    train = t.tensor(splits[0])
    src = t.randint(64, (10000, 64), generator=g)
    op = t.randint(4, src.shape, generator=g)
    src = t.where(op == 3, train[t.randint(40, src.shape, generator=g)], src)
    xx = prompts(src.flatten(), op.flatten(), g).view(10000, 64, 4)
    yy = table[src, op]
    history = []
    for step in range(10001):
        if step in STEPS:
            t.save(net.state_dict(), CACHE / f"{key}-{step}.pt")
            evaluate(net, key, step, ids, graph, pair, splits, table, history)
            print(
                key,
                step,
                round(time.time() - start, 1),
                history[-1]["train"],
                history[-1]["val"],
                flush=True,
            )
        if step == 10000:
            break
        opt.zero_grad(set_to_none=True)
        loss = t.nn.functional.cross_entropy(net(xx[step])[:, -1], yy[step])
        loss.backward()
        opt.step()


if __name__ == "__main__":
    with get_context("fork").Pool(13) as pool:
        pool.map(run, [(s, k) for s in range(5) for k in "ABCDE"], chunksize=1)
