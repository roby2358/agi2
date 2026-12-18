import csv, json, sys
from pathlib import Path
import numpy as np
from compiler import compile_maps, Frozen

sys.path.extend(["../ex08", "../ex13"])
from intertwining import mapped, gram
from geometry import residual, basis, operators, retrieve

out = Path("results")
prior = Path("../ex13/results")
rng = np.random.default_rng(14)
I = np.eye(32)
i = np.arange(32)
norm = np.linalg.norm


def save(name, rows):
    with (out / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def world(key):
    data = json.loads((prior / (key + ".json")).read_text())
    x, y = np.array(data["ids"]) - np.array([[0], [32]])
    edges = np.array(data["graph"])
    ops = [I[ids[e]].transpose(0, 2, 1) @ I[ids] for ids, e in zip((x, y), edges)]
    return x, y, ops, data["splits"]


def effective(m):
    s = np.linalg.svd(m, compute_uv=False)
    p = s[s > 1e-12] / s.sum()
    return np.exp(-p @ np.log(p))


def error(m, ops):
    return np.mean([residual(m, a, b) for a, b in zip(*ops)], axis=0)


def check(net, f, precision):
    z = np.vstack([I, rng.normal(size=(64, 32)), np.zeros((1, 32))])
    ref = z @ f.T
    actual = net.forward(z[:, None], np.array([0]), 0, hard=True)[0]
    scale = norm(ref, axis=1)
    worst = (norm(actual - ref, axis=1) / np.where(scale > 0, scale, 1)).max()
    matrix = norm(net.ov().sum(0) - f) / norm(f)
    assert max(worst, matrix) < (1e-10 if precision == np.float64 else 1e-5)
    return matrix, worst


x, y, ops, _ = world("A0")
P = I[y].T @ I[x]
H = I[np.roll(y, -16)].T @ I[x]
mix = 0.75 * P + 0.25 * H
X, Y = [np.linalg.qr(rng.normal(size=(32, 32)))[0] for _ in range(2)]
dense = Y.T @ P @ X
rot = [z.T @ a @ z for z, a in zip((X, Y), ops)]
assert (P * H == 0).all()
np.savez(
    out / "references.npz",
    P=P,
    H=H,
    mix=mix,
    X=X,
    Y=Y,
    dense=dense,
    relations=ops,
    rotated=rot,
)
checks = []
probes = []
for name, f, relations, s, t in [
    ("P", P, ops, I, I),
    ("H", H, ops, I, I),
    ("mix", mix, ops, I, I),
    ("dense", dense, rot, X, Y),
]:
    for width in [8, 32]:
        for dtype in [np.float32, np.float64]:
            net = compile_maps([f], relations, s, t, width, dtype=dtype)
            mat, forward = check(net, f, dtype)
            decoded = net.forward(net.w["payload"][:, None, :32], [0], 0, hard=True)[1]
            assert np.array_equal(
                decoded.argmax(1), (H if name == "H" else P).argmax(0)
            )
            checks.append(
                dict(
                    map=name,
                    width=width,
                    dtype=dtype.__name__,
                    matrix=mat,
                    forward=forward,
                    residual=error(f, relations),
                )
            )
        if name != "dense":
            continue
        for k in [32, 31, 8]:
            coords = []
            fitted = []
            scores = []
            for ids, z, rel in zip((x, y), (X, Y), rot):
                if k == 32:
                    p = I
                    op = rel
                    score = 1
                else:
                    center, p, _ = basis(z[ids], k)
                    op, score = operators(
                        (z[ids] - center) @ p, np.array([(i + 1) % 32, (-i) % 32])
                    )
                coords.append(p)
                fitted.append(op)
                scores.append(score)
            p, q = coords
            blocks = q.T @ net.ov() @ p
            m = blocks.sum(0)
            acc = (
                retrieve((X[x] - X.mean(0)) @ p, (Y[y] - Y.mean(0)) @ q, m) == i
            ).mean()
            probes.append(
                dict(
                    width=width,
                    k=k,
                    source=scores[0],
                    target=scores[1],
                    individual=error(blocks, fitted).mean(),
                    assembled=error(m, fitted),
                    accuracy=acc,
                )
            )
            if k == 32:
                assert acc == 1 and error(m, fitted) < 1e-10
save("checks", checks)
save("probes", probes)

sweep = []
for name, f in [("P", P), ("mix", mix)]:
    for width in [4, 8, 12, 16, 32]:
        for budget in range(1, 1 + int(np.ceil(32 / width))):
            net = compile_maps([f], ops, I, I, width, budget=budget)
            m = net.ov().sum(0)
            tail = norm(np.linalg.svd(f, compute_uv=False)[width * budget :])
            assert abs(norm(m - f) - tail) < 1e-10
            got, logits, att, _ = net.forward(I[:, None], [0], 0, hard=True)
            sweep.append(
                dict(
                    map=name,
                    width=width,
                    heads=budget,
                    parameters=net.info["parameters"],
                    rank=np.linalg.matrix_rank(m),
                    effective=effective(m),
                    ties=(
                        (abs(logits - logits.max(1, keepdims=True)) < 1e-10).sum(1) > 1
                    ).sum(),
                    tail=tail,
                    frobenius=norm(m - f),
                    vector=norm(got - f.T, axis=1).mean(),
                    mass=att[..., 0].mean(),
                    residual=error(m, ops),
                    accuracy=(logits.argmax(1) == P.argmax(0)).mean(),
                )
            )
save("budget", sweep)

routes = []
for groups in [1, 2]:
    for count in [1, 2, 6]:
        requested = np.repeat(np.arange(6), 32)
        rows = np.arange(len(requested))
        addresses = np.array(
            [rng.permutation((a + np.arange(count)) % 6) for a in requested]
        )
        pos = (addresses == requested[:, None]).argmax(1)
        entities = (np.tile(i, 6)[:, None] + (addresses - requested[:, None]) % 6) % 32
        payload = I[entities]
        src = payload[rows, pos]
        for mode in ["hard", 2, 5, 10, 20, "swap", "random", "drop"]:
            margin = mode if isinstance(mode, int) else 20
            net = compile_maps([P, H][:groups], ops, I, I, margin=margin)
            if mode == "swap":
                net.w["K"][:, :, 64:70] = np.roll(net.w["K"][:, :, 64:70], 1, axis=2)
            if mode == "random":
                for w in net.w["O"]:
                    w[32:64] = np.linalg.qr(rng.normal(size=(32, 8)))[0]
            if mode == "drop":
                net.w["V"][::4, 0] = 0
            if (groups, count, mode) == (2, 6, 20):
                np.savez_compressed(out / "weights.npz", **net.w)
                (out / "manifest.json").write_text(
                    json.dumps(net.info, indent=2) + "\n"
                )
                net = Frozen(
                    dict(np.load(out / "weights.npz")),
                    json.loads((out / "manifest.json").read_text()),
                    ops,
                )
            for g, f in enumerate([P, H][:groups]):
                got, logits, att, writes = net.forward(
                    payload, addresses, requested, g, mode == "hard"
                )
                active = np.arange(groups * 4) // 4 == g
                mass = att[rows, :, pos][:, active]
                leak = att[:, ~active, :count].sum(-1).mean() if groups == 2 else 0
                pred = (
                    1
                    if mode == "hard"
                    else 1 / (1 + (count + groups - 1) * np.exp(-margin))
                )
                if mode != "swap":
                    assert np.max(abs(mass - pred)) < 1e-12
                    if groups == 2:
                        assert (
                            abs(leak - count * np.exp(-margin) * pred) < 1e-12
                            or mode == "hard"
                        )
                m = net.ov()[active].sum(0)
                ref = src @ f.T
                delta = norm(got - ref, axis=1)
                commute = []
                for a, b in zip(*ops):
                    moved = payload.copy()
                    moved[rows, pos] = src @ a.T
                    after = net.forward(moved, addresses, requested, g, mode == "hard")[
                        0
                    ]
                    commute.append(norm(after - got @ b.T, axis=1).max())
                if mode == "hard":
                    assert max(delta.max(), *commute) < 1e-10
                if (groups, count, mode, g) == (2, 6, 20, 1):
                    trace = dict(
                        entities=entities[0],
                        addresses=addresses[0],
                        request=[g, 0],
                        attention=att[0],
                        writes=writes[0],
                        output=got[0],
                        reference=ref[0],
                    )
                    (out / "trace.json").write_text(
                        json.dumps(trace, default=lambda z: z.tolist(), indent=2) + "\n"
                    )
                routes.append(
                    dict(
                        groups=groups,
                        candidates=count,
                        mode=mode,
                        group=g,
                        parameters=net.info["parameters"],
                        rank=np.linalg.matrix_rank(m),
                        effective=effective(m),
                        expected=pred if mode != "swap" else "",
                        mass=mass.mean(),
                        leak=leak,
                        vector=delta.mean(),
                        worst=delta.max(),
                        residual=error(m, ops),
                        step=commute[0],
                        reflection=commute[1],
                        accuracy=(logits.argmax(1) == ref.argmax(1)).mean(),
                    )
                )
save("routing", routes)

templates = dict(np.load(out / "templates.npz"))
with (prior / "summary.csv").open() as f:
    trained = {r["run"]: r for r in csv.DictReader(f)}
comparison = []
refs = {}
for kind in "ABC":
    for seed in range(5):
        key = kind + str(seed)
        x, y, ops, splits = world(key)
        refs[key + "_ops"] = ops
        for direction in range(2):
            offset = 32 * direction
            target = 32 - offset
            a, b = ops if direction == 0 else ops[::-1]
            oracle = (I[y].T @ I[x]) if direction == 0 else (I[x].T @ I[y])
            anchors = np.array(splits[0]).reshape(2, -1) - np.array([[0], [32]])
            fit = mapped(I[anchors[direction]], I[anchors[1 - direction]], gram(a, b))
            refs[f"{key}_{direction}"] = fit
            for label, f in [("oracle", oracle), ("fit", fit)]:
                test = np.array(splits[2]).reshape(2, -1)[direction] - offset
                direct = (f[:, test].argmax(0) == oracle[:, test].argmax(0)).mean()
                before = error(f, (a, b))
                net = compile_maps([f], (a, b), I, I, addresses=2)
                mat, worst = check(net, f, np.float64)
                assert abs(error(net.ov().sum(0), (a, b)) - before) < 1e-10
                for task, template in templates.items():
                    tokens = template.copy()
                    src = np.tile(splits[2], 16)
                    rows = np.arange(len(src))
                    pos = tokens[:, 3] - 68
                    tokens[rows, pos] = src
                    keep = src // 32 == direction
                    tokens = tokens[keep]
                    pos = pos[keep]
                    local = src[keep] - offset
                    truth = oracle[:, local].argmax(0) + target
                    rows = np.arange(len(tokens))
                    other = tokens[rows, 1 - pos]
                    tokens[rows, 1 - pos] = np.where(
                        other == truth, (truth + 1) % 64, other
                    )
                    ids = tokens[:, :2] - offset
                    payload = I[ids % 32] * ((ids >= 0) & (ids < 32))[..., None]
                    got, logits, _, _ = net.forward(
                        payload, np.tile([0, 1], (len(rows), 1)), pos
                    )
                    scores = np.zeros((len(rows), 72))
                    scores[:, target : target + 32] = logits
                    acc = (scores.argmax(1) == truth).mean()
                    assert np.array_equal(
                        scores.argmax(1), target + f[:, local].argmax(0)
                    )
                    comparison.append(
                        dict(
                            run=key,
                            direction=direction,
                            map=label,
                            task=task,
                            parameters=net.info["parameters"],
                            direct=direct,
                            residual=before,
                            matrix=mat,
                            hard=worst,
                            soft=norm(got - f[:, local].T, axis=1).max(),
                            compiled=acc,
                            trained_both=trained[key][task],
                        )
                    )
save("comparison", comparison)
np.savez_compressed(out / "fits.npz", **refs)
for kind in "ABC":
    for task in templates:
        subset = [
            r
            for r in comparison
            if r["run"][0] == kind and r["task"] == task and r["map"] == "fit"
        ]
        print(
            kind,
            task,
            {
                k: float(np.mean([float(r[k]) for r in subset]))
                for k in ["direct", "residual", "compiled", "trained_both"]
            },
            max(r["hard"] for r in subset),
            max(r["soft"] for r in subset),
        )

# Five copies of the same competing entity can pool their attention mass.
stress = []
for margin in (1, 2):
    net = compile_maps([P], world("A0")[2], I, I, margin=margin)
    payload = I[(i[:, None] + np.array([0, 1, 1, 1, 1, 1])) % 32]
    got, scores, att, _ = net.forward(payload, np.arange(6), 0)
    acc = (scores.argmax(1) == P.argmax(0)).mean()
    assert acc == float(np.exp(margin) > 5)
    stress.append(
        dict(
            margin=margin,
            mass=att[0, 0, 0],
            competitor=att[0, 0, 1:6].sum(),
            accuracy=acc,
        )
    )
save("repeated", stress)
