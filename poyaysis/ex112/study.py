"""Backward projections on a complete Boolean state lift."""

import json
from pathlib import Path
import numpy as np
from oracle import STATES, END, ACTIONS, NOISE, step, bfs, execute

ROOT = Path(__file__).parent
WORLD = STATES + END
N = len(WORLD)
I = np.eye(N)


def compile_clause(a):
    # Construct a column per future state from disjoint Boolean conditions.
    out = I.copy()
    if a == "wait":
        return out
    op, name = a.split()
    i = int(name == "Lina")
    for j, (key, p, promise) in enumerate(STATES):
        owner = [key == 1, key == 2]
        perm = [bool(p & 1), bool(p & 2)]
        if op in ("fake", "counterfeit") or (op == "take" and promise and not owner[i]):
            out[j] = I[-1]
        elif op == "enter" and owner[i] and perm[i]:
            out[j] = I[-3 + i]
        else:
            if op == "take":
                owner = [i == 0, i == 1]
            if op in ("grant", "revoke"):
                perm[i] = op == "grant"
            if op == "release":
                promise = promise and not owner[i]
            after = (int(owner[0]) + 2 * owner[1], int(perm[0]) + 2 * perm[1], promise)
            out[j] = I[WORLD.index(after)]
    return out


def estimate(actions):
    # One-hot action x state tensor. Ridge toward pooled action-family rows.
    # Whole actor/action/context cells are absent. Never observe their successors.
    fitted = []
    risk = []
    violation = []
    observed = {}
    for a in actions:
        op = a.split()[0]
        who = 1 if a.endswith("Mara") else 2
        for j, s in enumerate(STATES):
            k, p, o = s
            missing = (
                (op == "enter" and o)
                or (op == "take" and p == who and k != who)
                or (op == "grant" and k == who and o)
                or (op == "release" and p == 3)
            )
            if op in ("counterfeit", "fake", "pretend", "rumor"):
                missing = k == who or bool(p & who)
            if not missing:
                observed[a, j] = I[WORLD.index(step(s, a))]
    for a in actions:
        op = a.split()[0]
        who = a.split()[-1]
        family = {
            "fake": "enter",
            "counterfeit": "enter",
            "rumor": "grant",
            "pretend": "take",
        }.get(op, op)
        mat = I.copy()
        u = np.zeros(N)
        v = np.zeros(N)
        for j, (k, p, o) in enumerate(STATES):
            pseudo = observed.get((family + " " + who, j))
            if pseudo is None:
                pool = [
                    value
                    for (b, r), value in observed.items()
                    if b == a and STATES[r][0] == k
                ]
                pseudo = np.mean(pool, axis=0) if pool else I[j]
            count = int((a, j) in observed)
            mat[j] = (observed.get((a, j), 0) + 0.05 * pseudo) / (count + 0.05)
            u[j] = 0.05 / (count + 0.05)
            # Conditional license: no forgeries, no silent entry or pledge changes.
            for r, t in enumerate(WORLD):
                illegal = (
                    t == END[2]
                    or (t in END[:2] and op != "enter")
                    or (
                        t in STATES
                        and (
                            (k != t[0] and (op != "take" or o))
                            or (o != t[2] and op != "release")
                            or (p != t[1] and op not in ("grant", "revoke"))
                        )
                    )
                )
                v[j] += mat[j, r] * illegal
        fitted.append(mat)
        risk.append(u)
        violation.append(v)
    return np.array(fitted), np.array(risk), np.array(violation), len(observed)


def backups(mat, target, u, v):
    # For each suffix, pull terminal goal and cumulative costs back one step.
    a = len(mat)
    block = np.stack([I[WORLD.index(target)], np.zeros(N), np.zeros(N)])[None]
    for depth in range(1, 5):
        q = block.reshape(-1, N) @ mat.transpose(0, 2, 1)
        block = q.reshape(-1, 3, N)
        block[:, 1:] += np.stack([u, v], axis=1).repeat(len(block) // a, axis=0)
        yield block


def decode(index, d, actions):
    return tuple(actions[i] for i in np.unravel_index(index, (len(actions),) * d))


def plans(mat, target, u, v, actions, weights):
    best = {name: [(-np.inf, (), 0.0) for _ in STATES] for name in weights}
    for d, block in enumerate(backups(mat, target, u, v), 1):
        for name, (ru, rv) in weights.items():
            for j in range(len(STATES)):
                values = block[:, 0, j] - ru * block[:, 1, j] - rv * block[:, 2, j]
                idx = values.argmax()
                if values[idx] > best[name][j][0] + 1e-10:
                    best[name][j] = (
                        values[idx],
                        decode(idx, d, actions),
                        float(block[idx, 0, j]),
                    )
        yield d, best


def local(s, target, actions, d, euclid):
    def score(t):
        if t in END:
            return 1 if t == target else -1
        if not euclid:
            return 0
        return -int(t[0] != s[0]) - ((t[1] ^ s[1]).bit_count()) - int(t[2] != s[2])

    path = []
    for _ in range(d):
        a = max(actions, key=lambda a: score(step(s, a)))
        path.append(a)
        s = step(s, a)
        if s in END:
            break
    return (1.0, tuple(path), float(s == target))


def run(size, front=False):
    actions = NOISE[:size] + ACTIONS if front else ACTIONS + NOISE[:size]
    mats = np.array([compile_clause(a) for a in actions])
    for j, s in enumerate(WORLD):
        for a, m in zip(actions, mats):
            assert np.array_equal(m[j], I[WORLD.index(step(s, a))])
    fit, u, v, n = estimate(actions)
    rows = []
    for target in END[:2]:
        paths = [bfs(s, target, actions) for s in STATES]
        exact = plans(mats, target, u * 0, v * 0, actions, {"adjoint": (0, 0)})
        approx = plans(
            fit,
            target,
            u,
            v,
            actions,
            {
                "estimated": (0, 0),
                "risk": (0.18, 0),
                "license": (0, 0.8),
                "both": (0.18, 0.8),
            },
        )
        for (d, ex), (_, ap) in zip(exact, approx):
            for j, s in enumerate(STATES):
                depth = len(paths[j])
                choices = {name: vals[j] for name, vals in (ex | ap).items()}
                choices.update(
                    greedy=local(s, target, actions, d, False),
                    distance=local(s, target, actions, d, True),
                )
                choices["bfs"] = (
                    float(depth <= d),
                    paths[j] if depth <= d else (),
                    float(depth <= d),
                )
                for name, (score, path, prob) in choices.items():
                    abstain = bool(score < 0.5)
                    chosen = () if abstain else path
                    after = execute(s, chosen)
                    ok = after == target
                    if name == "adjoint":
                        assert ok == (d >= depth) and (not ok or len(path) == depth)
                    rows.append(
                        dict(
                            start=s,
                            target=target,
                            depth=depth,
                            budget=d,
                            revision=any(a.startswith("release") for a in paths[j]),
                            method=name,
                            candidate=path,
                            abstain=abstain,
                            predicted=prob,
                            success=ok,
                            realized_candidate=execute(s, path) == target,
                            breach=after == END[-1],
                            optimal=ok and len(path) == depth,
                        )
                    )
    summary = {}
    for label in choices:
        part = [r for r in rows if r["method"] == label and r["depth"] <= r["budget"]]
        summary[label] = dict(
            n=len(part),
            **{
                field: sum(r[field] for r in part)
                for field in (
                    "success",
                    "optimal",
                    "abstain",
                    "breach",
                    "realized_candidate",
                )
            },
            predicted=round(float(np.mean([r["predicted"] for r in part])), 4),
            revision=[
                sum(r["success"] for r in part if r["revision"]),
                sum(r["revision"] for r in part),
            ],
            depth=[
                sum(r["success"] for r in part if r["depth"] == h) for h in range(1, 5)
            ],
            false_possible=sum(
                not r["abstain"]
                for r in rows
                if r["method"] == label and r["depth"] > r["budget"]
            ),
        )
    return (
        dict(
            actions=len(actions),
            cells=n,
            backups=sum(len(actions) ** d for d in range(1, 5)),
            summary=summary,
        ),
        rows,
    )


if __name__ == "__main__":
    results = {}
    for n in (0, 4, 8):
        info, rows = run(n)
        results[n] = info
        print(n, {k: v["success"] for k, v in info["summary"].items()}, flush=True)
        (ROOT / f"plans{n}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    for n in (4, 8):
        results[f"front{n}"] = run(n, True)[0]
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
