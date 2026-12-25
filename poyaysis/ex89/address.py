"""Fit phase-blind score forms from moments of the two ex88 states."""

from pathlib import Path
import json
import torch
from rank import inputs
from loop import rms
from shared import Shared, features, attention, advance, compact, mix
from hard_positions import stream, balanced, fit, predict, lookup, behavior, paired


def raw(w, x, ids, phase):
    if phase == 0:
        return w["token_scores"][:, ids[:, :, None], ids[:, None, :]].transpose(0, 1)
    h = compact(x, w["lift"]).unsqueeze(1)
    return h @ w["state_scores"] @ h.transpose(-1, -2)


def moments(w, x, ids, phase, u):
    # G = Z'Z/N; RHS = Z' teacher_scores Z/N² for all within-phase pairs.
    z = features(x, u).flatten(0, 1)
    g = z.T @ z / len(z)
    if phase == 0:
        cross = z.new_zeros(384, z.size(1)).index_add_(0, ids.flatten(), z) / len(z)
        teacher = w["token_scores"]
    else:
        h = compact(x, w["lift"]).flatten(0, 1)
        cross = h.T @ z / len(z)
        teacher = w["state_scores"]
    return g, cross.T @ teacher @ cross


def solve(stats):
    # Simultaneously diagonalize G0 and G1 by whitening their sum.
    # Each form then solves an elementwise equation, even at full width.
    gram, rhs = map(sum, zip(*stats))
    d, q = torch.linalg.eigh(gram)
    whitening = q / d.sqrt()
    _, rotation = torch.linalg.eigh(whitening.T @ stats[0][0] @ whitening)
    basis = whitening @ rotation
    diag = [(basis.T @ g @ basis).diagonal() for g, _ in stats]
    denom = sum(torch.outer(v, v) for v in diag)
    return (basis @ ((basis.T @ rhs @ basis) / denom) @ basis.T).contiguous()


def compile_rules(net, ids):
    w = net.w
    x = w["embed"][ids]
    states = (x, net(ids)[1][1])
    pool = torch.cat([rms(y).flatten(0, 1) for y in states])
    pool -= pool.mean(0)
    basis = torch.linalg.eigh(pool.T @ pool)[1].flip(1)
    rules = {}
    for rank in (32, 24):
        u = basis[:, :rank].contiguous()
        stats = [moments(w, y, ids, i, u) for i, y in enumerate(states)]
        separate = [solve([s]) for s in stats]
        rules[f"separate{rank}"] = (u, separate)
        if rank == 32:
            for name, b in zip(
                ("shared", "transfer0", "transfer1", "position"),
                (solve(stats), *separate, torch.zeros_like(separate[0])),
            ):
                rules[name] = (u, [b, b])
    for rank in (64, 128):
        u = basis[:, :rank].contiguous()
        shared = solve([moments(w, y, ids, i, u) for i, y in enumerate(states)])
        rules[f"shared{rank}"] = (u, [shared, shared])
    return rules


def local(a, b, z):
    # Projected state transported along the two sets of attention weights.
    truth = b @ z.unsqueeze(1)
    err = (a - b) @ z.unsqueeze(1)
    return dict(
        tv=((a - b).abs().sum(-1) / 2).mean((0, 2)).tolist(),
        same=(a.argmax(-1) == b.argmax(-1)).double().mean((0, 2)).tolist(),
        relative=(err.square().sum((0, 2, 3)) / truth.square().sum((0, 2, 3)))
        .sqrt()
        .tolist(),
    )


def evaluate(net, ids, rules, ref, miss):
    w = net.w
    stock, trace = net(ids)
    states = [w["embed"][ids], trace[1]]
    original = [mix(raw(w, x, ids, i), w["position"]) for i, x in enumerate(states)]
    baseline = states[0]
    for i, a in enumerate(original):
        _, baseline = advance(w, ids, baseline, a, i)
        torch.testing.assert_close(baseline, trace[2 * i + 1], atol=1e-10, rtol=0)
    masks = dict(all=torch.ones_like(miss), miss=miss)
    result = {"ex88": behavior(stock, ref, masks)}
    outputs = {}
    for name, (u, forms) in rules.items():
        x = states[0]
        details = []
        for i, y in enumerate(states):
            a = attention(y, u, forms[i], w["position"])
            details.append(local(a, original[i], rms(y) @ u))
            live = a if i == 0 else attention(x, u, forms[i], w["position"])
            _, x = advance(w, ids, x, live, i)
        p = net.decode(ids, x)
        if name == "shared":
            saved = torch.jit.load("build/shared.pt")
            torch.testing.assert_close(saved(ids)[0], p, atol=1e-10, rtol=0)
        outputs[name] = p
        row = behavior(p, ref, masks)
        row.update(
            local=details,
            sim=behavior(p, stock, masks),
            gain=paired(p, stock, ref, miss),
        )
        result[name] = row
        print(
            name,
            row["all"]["top"],
            row["miss"]["top"],
            row["sim"]["all"]["top"],
            flush=True,
        )
    for name in ("separate24", "separate32", "position", "shared64", "shared128"):
        result[name]["vs_shared"] = paired(outputs[name], outputs["shared"], ref, miss)
    return dict(count=int(ids.numel()), miss=int(miss.sum()), scores=result)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    net = torch.jit.load("../ex88/build/loop.pt")
    m, train, _ = inputs()
    rules = compile_rules(net, train[:192])
    u, forms = rules["shared"]
    block = torch.jit.script(Shared(net.w, u, forms[0]))
    block.save("build/shared.pt")
    print("saved", flush=True)
    table = fit(train, predict(m, train))
    results = {}
    for name, ids in (
        ("poems", stream(m, 89000, 2)),
        ("balanced", balanced(89002, 48)),
    ):
        assert not set(map(tuple, ids.tolist())) & set(map(tuple, train.tolist()))
        ref = predict(m, ids)
        miss = lookup(table, ids)[0].argmax(-1) != ref.argmax(-1)
        results[name] = evaluate(net, ids, rules, ref, miss)
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
