"""Split FFN0's residual write into labeled signed counting programs."""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROLES = ("induction", "semantics", "structure")
LEVELS = (1, 3, 7, 15, 31, 63)


def request(ids, level, program):
    return (
        struct.pack("<iii", level, *ids.shape)
        + program
        + np.asarray(ids, dtype="<i4").tobytes()
    )


def pairs(vocab, seed, n):
    rng = np.random.default_rng(seed)
    pronouns = [vocab.index(c) for c in "我你妳她們他"]
    pool = [i for i, c in enumerate(vocab) if "一" <= c <= "鿿" and i not in pronouns]
    base = np.stack([rng.choice(pool, 16, replace=False) for _ in range(n)])
    spare = base[:, 0].copy()
    base[:, 0] = vocab.index("~")
    base[:, 11] = vocab.index("，")
    trials = np.tile(base, (3, 2, 1, 1))
    # A previous matching character supplies a candidate successor.
    trials[0, 1, :, 6] = base[:, -1]
    trials[1, 1, :, -1] = rng.choice(pronouns, n)
    # Move the comma to create an opening, keeping the query fixed.
    trials[2, 1, :, 11] = base[:, 14]
    trials[2, 1, :, 14] = base[:, 11]
    control = trials.copy()
    control[0, 1, :, 6] = spare
    control[1, 1, :, -1] = spare
    control[2, 1] = base
    control[2, 1, :, 10] = base[:, 14]
    control[2, 1, :, 14] = base[:, 10]
    return np.concatenate([trials, control]).reshape(-1, 16)


def activations(ids):
    raw = subprocess.check_output(["build/probe"], input=request(ids, -1, b""))
    rows = np.frombuffer(raw, "<f8").reshape(-1, 128)
    return rows[:512].reshape(4, 128, 128), rows[512:]


def observe(ids):
    weights, rows = activations(ids)
    return weights, rows.reshape(6, 2, -1, 128)


def sensitivity(acts):
    return np.mean((acts[:, 1] - acts[:, 0]) ** 2, axis=1)


def partition(acts):
    power = sensitivity(acts)
    # Compare a neuron's fraction of the total response to each manipulation.
    return (power / power.sum(1, keepdims=True)).argmax(0).astype("u1")


def compile_program(w, roles, level):
    scales = np.zeros((128, 3))
    codes = np.zeros_like(w, dtype="i1")
    for g in range(3):
        mask = roles == g
        if not mask.any():
            continue
        block = w[:, mask]
        scale = np.max(np.abs(block), axis=1, keepdims=True) / level
        scaled = np.divide(block, scale, out=np.zeros_like(block), where=scale > 0)
        codes[:, mask] = np.rint(scaled)
        scales[:, g] = scale[:, 0]
    reconstructed = codes * scales[:, roles]
    return (
        roles.astype("u1").tobytes() + codes.tobytes() + scales.astype("<f8").tobytes(),
        reconstructed,
    )


def remove_paths(w, roles, acts):
    # How much of each matched change is lost by removing one group's output?
    delta = acts[:, 1] - acts[:, 0]
    full = delta @ w.T
    return [
        [
            float(
                np.linalg.norm(row[:, roles == g] @ w[:, roles == g].T)
                / np.linalg.norm(full[i])
            )
            for g in range(3)
        ]
        for i, row in enumerate(delta)
    ]


def run_batches(ids, programs):
    # One calibration for all programs. Stream output to avoid retaining all logits.
    payload = b"".join(request(ids, level, program) for level, program in programs)
    with tempfile.TemporaryFile() as file:
        subprocess.run(["build/probe"], input=payload, stdout=file, check=True)
        file.seek(4 * 128 * 128 * 8)
        for _ in programs:
            yield np.fromfile(file, "<f8", ids.size * 384).reshape(-1, 384)


def compare(scores, ref):
    return dict(
        top=float(np.mean(scores.argmax(1) == ref.argmax(1))),
        tv=float(np.abs(np.exp(scores) - np.exp(ref)).sum(1).mean() / 2),
    )


def main(sim):
    vocab = json.loads((sim / "build/config.json").read_text())["vocab"]
    weights, fit = observe(pairs(vocab, 8101, 1024))
    _, test = observe(pairs(vocab, 8102, 1024))
    w = weights[0]
    roles = partition(fit[:3])
    random = np.random.default_rng(8103).permutation(roles)
    result = dict(
        groups={
            name: np.flatnonzero(roles == g).tolist() for g, name in enumerate(ROLES)
        },
        held_role_agreement=float(np.mean(partition(test[:3]) == roles)),
        relative_write_change=remove_paths(w, roles, test),
        shuffled_change=remove_paths(w, random, test),
    )
    print("Repeated group assignments", result["held_role_agreement"], flush=True)
    contexts = json.loads((sim / "simulations.json").read_text())["shared"]["contexts"]
    lookup = {c: i for i, c in enumerate(vocab)}
    ids = np.array([[lookup.get(c, 1) for c in s] for s in contexts])
    result["positions"] = int(ids.size)
    programs = [(-2, b""), (0, b"")]
    models = {}
    for name, groups in [("roles", roles), ("shuffle", random), ("single", roles * 0)]:
        for level in LEVELS:
            program, approx = compile_program(w, groups, level)
            programs.append((level, program))
            models[f"{name}-{level}"] = dict(
                relative_error=float(np.linalg.norm(w - approx) / np.linalg.norm(w))
            )
    programs.append((1, compile_program(w * 0, roles, 1)[0]))
    models["noFF0"] = {}
    for level in LEVELS:
        program = compile_program(w, roles, level)[0]
        program += b"".join(
            compile_program(a, roles * 0, level)[0] for a in weights[1:]
        )
        programs.append((100 + level, program))
        models[f"all-{level}"] = {}
    batches = run_batches(ids, programs)
    exact, baseline = next(batches), next(batches)
    result["baseline"] = compare(baseline, exact)
    print("baseline", result["baseline"], flush=True)
    for scores, (name, metrics) in zip(batches, models.items()):
        metrics.update(discrete=compare(scores, baseline), exact=compare(scores, exact))
        print(name, metrics, flush=True)
    result["models"] = models
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
