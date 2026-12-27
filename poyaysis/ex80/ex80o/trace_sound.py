"""Remove donor contrasts at one operation while preserving the host and prompt."""

import json
from pathlib import Path
import numpy as np
from study import (
    CUE,
    N,
    LETTER,
    Daughter,
    backgrounds,
    gaps,
    interval,
    intervene,
    masks,
    rms_norm,
    torch,
)

END = CUE + 2
HEADS = ("L0H0", "L0H1", "L1H0", "L1H1")


def midpoint(x):
    paired = x.reshape(-1, 2, *x.shape[1:])
    return paired.mean(1, keepdim=True).expand_as(paired).reshape_as(x)


def head(m, h, layer, i):
    key = f"layers.{layer}.heads.{i}"
    w = m.W
    a = m._scores(h, key, i).softmax(-1)
    # Value and output projections commute with pooling across positions.
    v = (h @ w[key + ".v"].T) @ w[key + ".o"].T
    return a, v


def edits(a, v):
    write = a @ v
    yield "write", midpoint(write)
    yield "attention", midpoint(a) @ v
    yield "value", a @ midpoint(v)
    # Intervene on each source's weighted contribution, including its address.
    cue = a[:, :, CUE : CUE + 1] * v[:, CUE : CUE + 1]
    yield "cue", write - cue + midpoint(cue)
    yield "other", cue + midpoint(write - cue)


def ff(m, x, layer):
    key = f"layers.{layer}"
    return (rms_norm(x) @ m.W[key + ".first"].T).relu() @ m.W[key + ".second"].T


def layer_writes(m, x, layer):
    h = rms_norm(x)
    av = [head(m, h, layer, i) for i in range(2)]
    writes = [a @ v for a, v in av]
    return av, writes


def variants(av, writes, layer):
    for i, (a, v) in enumerate(av):
        for op, edited in edits(a, v):
            yield f"L{layer}H{i}.{op}", edited + writes[1 - i]
    yield f"L{layer}.both", midpoint(sum(writes))


def final(m, x):
    last = x[:, -1:]
    return last + ff(m, last, 1)


def trace(m, x):
    av, w = layer_writes(m, x, 0)
    y = x + sum(w)
    f = ff(m, y, 0)
    z = y + f
    av1, w1 = layer_writes(m, z, 1)
    pre = z + sum(w1)
    yield "intact", final(m, pre)
    yield "FF1", pre[:, -1:] + midpoint(ff(m, pre[:, -1:], 1))
    for name, write in variants(av1, w1, 1):
        yield name, final(m, z + write)

    # A change upstream must propagate through both contextual heads.
    def downstream(state):
        _, writes = layer_writes(m, state, 1)
        return final(m, state + sum(writes))

    yield "FF0", downstream(y + midpoint(f))
    for name, write in variants(av, w, 0):
        y0 = x + write
        state = y0 + ff(m, y0, 0)
        yield name, downstream(state)
        if name == "L0.both":
            _, writes = layer_writes(m, state, 1)
            yield "both_layers", final(m, state + midpoint(sum(writes)))


def batch(m, base, pair, stop):
    rows = base.copy()
    rows[:, CUE] = pair[0]
    mask = masks(rows, pair)
    valid = mask.any(2).all(1)
    rows, mask = rows[valid][:N, : END + 1], torch.tensor(mask[valid][:N])
    assert len(rows) == N
    if stop:
        rows[:, CUE + 1] = m.id["。"]
    return intervene(m, rows, pair)[1], mask


def run(m, base, records, stop):
    outputs = {}
    for r in records:
        x, mask = batch(m, base, m.encode(r["chars"]), stop)
        scores = {}
        for name, state in trace(m, x):
            logits = rms_norm(state) @ m.unembed.T + m.W["bias"][END]
            scores[name] = float(gaps(logits, mask).mean())
        assert abs(scores["intact"] - r["full"][2]) < 1e-12
        assert abs(scores["both_layers"]) < 1e-12
        outputs[r["chars"]] = scores
    return outputs


def summarize(rows):
    intact = np.array([r["intact"] for r in rows])
    losses = {
        k: intact - np.array([r[k] for r in rows]) for k in rows[0] if k != "intact"
    }
    for name in HEADS:
        losses[name + ".value_minus_attention"] = (
            losses[name + ".value"] - losses[name + ".attention"]
        )
    return dict(
        intact=interval(intact), loss={k: interval(x) for k, x in losses.items()}
    )


def synthetic(m):
    rng = np.random.default_rng(801403)
    rows = np.stack(
        [rng.choice(np.flatnonzero(LETTER), CUE + 8, replace=False) for _ in range(160)]
    )
    rows[:, 0] = 0
    rows[:, CUE - 1] = m.id["，"]
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../../ex76")
    original = json.loads(Path("../ex80n/results.json").read_text())
    follow = json.loads(Path("../ex80n/follow.json").read_text())
    result = {}
    for name, base, data in [
        ("poems", backgrounds(m), original),
        ("letters", synthetic(m), follow["letters"]),
        ("stop", synthetic(m), follow["stop"]),
    ]:
        rows = run(m, base, data["rows"], name == "stop")
        all_pairs = summarize(list(rows.values()))
        subset = summarize([rows[c] for c in original["disjoint"]])
        result[name] = dict(all=all_pairs, disjoint=subset, pairs=rows)
        print(name, all_pairs["intact"], flush=True)
        for k, v in all_pairs["loss"].items():
            print(k, np.round(v, 5), flush=True)
    Path("results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
