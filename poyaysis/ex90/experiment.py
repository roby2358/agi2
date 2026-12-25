"""Ex90 factorial controls and depth sweep."""

import torch, json
from pathlib import Path
from rank import inputs
from address import raw
from loop import rms
from shared import mix
from structural import Recurrent
from compiler import compile_blocks, original_values
from hard_positions import (
    stream,
    balanced,
    fit,
    predict,
    lookup,
    behavior,
    paired,
    states,
    final,
    subsets,
)

DEPTH = (1, 2, 3, 4, 8, 16, 32)
ARMS = dict(A=0, B=1, C=2, D=4, E=3, F=5, G=6, H=7)


def hybrid(net, ids, block, bits, linear=None, position=False):
    w = net.w
    x = w["embed"][ids]
    for i in range(2):
        if position:
            a = (
                w["position"][:2, : ids.size(1), : ids.size(1)]
                .masked_fill(
                    torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).triu(1),
                    -torch.inf,
                )
                .softmax(-1)
            )
        elif bits & 1:
            a = block.address(x)
        else:
            a = mix(raw(w, x, ids, i), w["position"])
        v = block.value(x) if bits & 2 else original_values(w, x, ids, i)
        mid = x + (a @ v).sum(1)
        if linear is not None:
            x = mid + rms(mid) @ linear
        elif bits & 4:
            x = mid + block.activation(mid) @ block.express
        else:
            sl = slice(128 * i, 128 * (i + 1))
            x = mid + (rms(mid) @ w["recognize"][:, sl]).relu() @ w["express"][sl]
    return net.decode(ids, x)


def score(p, ref, stock, masks):
    row = behavior(p, ref, masks)
    row["sim"] = behavior(p, stock, masks)["all"]
    return row


def sweep(model, ids, ref, stock, masks):
    x = model.w["embed"][ids]
    rows = {}
    energies = []
    last = None
    block = model.block
    for n in range(1, 33):
        if n <= 2:
            mid = x + (block.address(x) @ block.value(x)).sum(1)
            energies.append(block.activation(mid).square().sum((0, 1)))
        y = block(x)
        if n in DEPTH:
            p = model.decode(ids, y)
            if not torch.isfinite(p).all():
                raise ValueError("nonfinite prediction")
            row = score(p, ref, stock, masks)
            row.update(
                rms=float(y.square().mean().sqrt()),
                step=float((y - x).norm() / x.norm()),
                two_step=(
                    float((y - last).norm() / last.norm()) if last is not None else None
                ),
            )
            rows[n] = row
        last, x = x, y
    energy = torch.stack(energies)
    total = energy.sum(0)
    use = energy.min(0).values / total.clamp_min(1e-30)
    both = use >= 0.1
    return dict(
        depth=rows,
        active=int(both.sum()),
        energy_share=float(total[both].sum() / total.sum()),
        median_minority=float(use.median()),
    )


def review(net, model, blocks, linear, m, table, ids):
    x, _, a = states(m, ids)
    ref = final(m, ids, x, a)
    groups = subsets(ref, lookup(table, ids)[0], final(m, ids, x, torch.zeros_like(a)))
    masks = {k: groups[k] for k in ("all", "miss", "both")}
    stock = net(ids)[0]
    h = model(ids)
    report = {}

    def add(name, p):
        row = score(p, ref, stock, masks)
        row["H_gain"] = paired(h, p, ref, masks["miss"])
        report[name] = row
        print(name, *(round(row[k]["top"] * 100, 2) for k in masks), flush=True)

    for name, bits in ARMS.items():
        p = hybrid(net, ids, blocks[128], bits)
        if name in ("A", "H"):
            torch.testing.assert_close(
                p, stock if name == "A" else h, atol=1e-10, rtol=0
            )
        add(name, p)
    for k in (64, 192, 256, "random"):
        add(str(k), hybrid(net, ids, blocks[k], 7))
    add("position", hybrid(net, ids, blocks[128], 7, position=True))
    add("linear", hybrid(net, ids, blocks[128], 7, linear=linear))
    add("last_two", lookup(table, ids)[0])
    return dict(
        counts={k: int(v.sum()) for k, v in masks.items()},
        arms=report,
        **sweep(model, ids, ref, stock, masks),
    )


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    net = torch.jit.load("../ex88/build/loop.pt")
    m, train, _ = inputs()
    blocks, linear, selection = compile_blocks(net, train[:192])
    program = Recurrent(net.w, blocks[128])
    torch.jit.script(program).save("build/structural.pt")
    Path("build/vocab.json").write_text(json.dumps(m.vocab, ensure_ascii=False))
    model = torch.jit.load("build/structural.pt")
    print("compiled", flush=True)
    results = dict(
        selected=selection[:128],
        block_scalars=sum(t.numel() for t in model.block.buffers()),
        outside=sum(v.numel() for v in model.w.values()),
    )
    table = fit(train, predict(m, train))
    for name, ids in (
        ("poems", stream(m, 90000, 2)),
        ("balanced", balanced(90002, 48)),
    ):
        assert not set(map(tuple, train.tolist())) & set(map(tuple, ids.tolist()))
        results[name] = review(net, model, blocks, linear, m, table, ids)
        Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
