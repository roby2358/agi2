import sys
from pathlib import Path

import numpy as np

for folder in ("ex08", "ex14"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / folder))
from compiler import compile_maps
from intertwining import gram, mapped

families = [
    {"rules", "runs", "commands", "leads"},
    {"administers", "oversees", "manages"},
]


def compatible(v, w):
    return v == w or any({v, w} <= g for g in families)


def search(left, right, anchor, known=True):
    """Maximum common directed edges under injective node and label maps."""
    best = []

    def visit(todo, nodes, verbs, pairs):
        if best and len(todo) + len(pairs) < len(best[0]["pairs"]):
            return
        if not todo:
            if best and len(pairs) > len(best[0]["pairs"]):
                best.clear()
            best.append({"nodes": nodes, "verbs": verbs, "pairs": pairs})
            return
        x, *rest = todo
        a, v, b = x
        for y in sorted(right):
            c, w, d = y
            if known and not compatible(v, w):
                continue
            if verbs.get(v, w) != w or nodes.get(a, c) != c or nodes.get(b, d) != d:
                continue
            if (a == b) != (c == d):
                continue
            n = nodes | {a: c, b: d}
            r = verbs | {v: w}
            if len(set(n.values())) == len(n) and len(set(r.values())) == len(r):
                visit(rest, n, r, pairs + [(x, y)])
        visit(rest, nodes, verbs, pairs)

    visit(sorted(left), anchor, {}, [])
    return best


def fit(match, left, right, anchor, oracle=None):
    src, dst = sorted(left), sorted(right)
    eye = np.eye(max(len(src), len(dst)))

    def operators(side, names):
        mats = []
        for v in sorted(match["verbs"]):
            op = np.zeros_like(eye)
            for pair in match["pairs"]:
                if pair[0][1] == v:
                    a, _, b = pair[side]
                    op[names.index(b), names.index(a)] = 1
            mats.extend([op, op.T])
        return np.stack(mats)

    x, y = operators(0, src), operators(1, dst)
    a = eye[[src.index(i) for i in anchor]]
    b = eye[[dst.index(i) for i in anchor.values()]]
    f = mapped(a, b, gram(x, y))
    if oracle is not None:
        f.fill(0)
        for i, j in oracle.items():
            if i in src and j in dst:
                f[dst.index(j), src.index(i)] = 1
    return f, {
        "source": src,
        "target": dst,
        "F": f.tolist(),
        "residual": float(np.linalg.norm(f @ x - y @ f)),
        "anchor": anchor,
    }


def execute(f, meta, role, mode):
    src, dst = meta["source"], meta["target"]
    i = src.index(role)
    if mode == "shuffle":
        f = np.roll(f, 1, axis=0)
    if not np.linalg.norm(f[:, i]):
        return None
    eye = np.eye(len(f))
    model = compile_maps([f], [], eye, eye, width=2, addresses=2)
    j = (i + 1) % len(src)
    payload = eye[[i, j]][None]
    direct = f[:, i]
    meta.update(
        manifest=model.info, role=role, distractor=src[j], direct=direct.tolist()
    )

    def decode(z):
        vals = z[: len(dst)]
        if max(vals) < 1e-7 or np.isclose(vals, max(vals)).sum() != 1:
            return None
        return dst[int(vals.argmax())]

    answers = {"direct": decode(direct)}
    for route in ("hard", "soft", "wrong"):
        out, _, att, _ = model.forward(
            payload,
            np.array([[0, 1]]),
            np.array([int(route == "wrong")]),
            hard=route != "soft",
        )
        answers[route] = decode(out[0])
        meta[route] = {
            "error": float(np.linalg.norm(out[0] - direct)),
            "mass": float(att[0, :, 0].mean()),
            "vector": out[0].tolist(),
        }
    meta["answers"] = answers
    return answers.get(mode, answers["hard"])
