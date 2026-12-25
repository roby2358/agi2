"""Compare shared signed sums and repeated local patterns on ex81 routes."""

import json
import sys
import os
import subprocess
from relations import relation_control, tie_routes
from packed import encode, decode
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex81"))
from factors import ROLES, compile_program, compare, run_batches

LIMIT = 3
RAW_BITS = 4 * 128 * 128 * 3
RANKS = (4, 16, 32, 64)
PATTERNS = ((8, 32), (4, 16), (4, 64), (4, 256))


def original():
    # The probe emits its four matrices before accepting any prompts.
    block = subprocess.check_output([HERE.parent / "ex81/build/probe"], input=b"")
    matrices = np.frombuffer(block, "<f8").reshape(4, 128, 128)
    groups = json.loads((HERE.parent / "ex81/results.json").read_text())["groups"]
    roles = np.zeros(128, dtype="u1")
    for index, name in enumerate(ROLES):
        roles[groups[name]] = index
    programs = [
        compile_program(w, roles if i == 0 else roles * 0, LIMIT)[0]
        for i, w in enumerate(matrices)
    ]
    return programs, np.stack(
        [np.frombuffer(p, "i1", 16384, 128).reshape(128, 128) for p in programs]
    )


def replace_codes(programs, codes):
    return b"".join(
        p[:128] + c.astype("i1").tobytes() + p[128 + 16384 :]
        for p, c in zip(programs, codes)
    )


def ternary(response):
    return np.sign(response) * (np.abs(response) >= 0.45 * np.max(np.abs(response)))


def signed_sum(residual):
    # Alternate two signed selectors. Choose their gain by least squares.
    u, _, v = np.linalg.svd(residual, full_matrices=False)
    left = ternary(u[:, 0])
    best = None
    for _ in range(6):
        right = ternary(left @ residual)
        left = ternary(residual @ right)
        size = (left @ left) * (right @ right)
        if not size:
            break
        dot = left @ residual @ right
        gain = dot / size
        if best is None or gain * dot > best[0]:
            best = (gain * dot, left, right, np.float32(gain))
    if best is None:
        return np.zeros(len(u)), np.zeros(v.shape[1]), 0.0
    return best[1:]


def shared(codes, ranks):
    residual = codes.astype(float)
    for k in range(1, max(ranks) + 1):
        for matrix in residual:
            left, right, gain = signed_sum(matrix)
            matrix -= gain * np.outer(left, right)
        if k in ranks:
            yield f"sum-{k}", 4 * k * (2 * 128 * 2 + 32), np.clip(
                np.rint(codes - residual), -3, 3
            ).astype("i1")


def canonical(blocks):
    first = np.argmax(blocks != 0, axis=1)
    sign = np.where(blocks[np.arange(len(blocks)), first] < 0, -1, 1)
    return blocks * sign[:, None]


def dictionary(blocks, count):
    keys, frequency = np.unique(canonical(blocks), axis=0, return_counts=True)
    return keys[np.argsort(-frequency, kind="stable")[:count]]


def encode_blocks(blocks, book):
    # Match a prototype or its negative with minimum squared error.
    scores = blocks.astype(float) @ book.T
    choice = np.argmax(2 * np.abs(scores) - (book.astype(float) ** 2).sum(1), axis=1)
    return encode(book, choice, scores[np.arange(len(blocks)), choice] < 0)


def local(codes, settings):
    for width, count in settings:
        blocks = codes.reshape(-1, width)
        book = dictionary(blocks, count)
        blob = encode_blocks(blocks, book)
        yield f"local-{width}-{count}", 8 * len(blob), decode(
            blob, width, len(book)
        ).reshape(codes.shape)


def recover(original, approx):
    mask = original != 0
    return dict(
        match=float((original == approx).mean()),
        nonzero=float((original[mask] == approx[mask]).mean()),
        error=float(
            np.linalg.norm(original.astype(float) - approx) / np.linalg.norm(original)
        ),
    )


def shuffled(codes, seed):
    return np.random.default_rng(seed).permuted(codes, axis=-1)


def candidates(codes):
    yield from shared(codes, RANKS)
    yield from local(codes, PATTERNS)
    bits = 4 * 64 * (2 * 7 + 1 + 128 * 3)
    yield "paired", bits, tie_routes(codes, False)
    yield "random-pairs", bits, tie_routes(codes, True)


def study(codes):
    report = {}
    reconstructed = {}
    for name, bits, approx in candidates(codes):
        report[name] = dict(bits=bits, routes=recover(codes, approx), null=[])
        reconstructed[name] = approx
        print(name, bits, report[name]["routes"], flush=True)
    for seed in range(8200, 8205):
        null = shuffled(codes, seed)
        for name, _, approx in candidates(null):
            report[name]["null"].append(recover(null, approx))
    return report, reconstructed


def evaluate(sim, programs, report, reconstructed):
    vocab = json.loads((sim / "build/config.json").read_text())["vocab"]
    lookup_ids = {c: i for i, c in enumerate(vocab)}
    prompts = json.loads((sim / "simulations.json").read_text())["shared"]["contexts"]
    ids = np.array([[lookup_ids.get(c, 1) for c in s] for s in prompts])
    runs = [(-2, b""), (0, b""), (103, b"".join(programs))]
    for name, approx in reconstructed.items():
        runs.append((103, replace_codes(programs, approx)))
    batches = run_batches(ids, runs)
    exact, discrete, seven = next(batches), next(batches), next(batches)
    baseline = dict(discrete=compare(seven, discrete), exact=compare(seven, exact))
    for name, logits in zip(reconstructed, batches):
        report[name].update(
            seven=compare(logits, seven),
            discrete=compare(logits, discrete),
            exact=compare(logits, exact),
        )
        print(name, report[name]["seven"], flush=True)
    return dict(positions=ids.size, baseline=baseline)


def main(sim):
    programs, codes = original()
    report, reconstructed = study(codes)
    for name, approx, bits in [
        ("zero", codes * 0, 0),
        ("permuted", shuffled(codes, 8299), RAW_BITS),
    ]:
        reconstructed[name] = approx
        report[name] = dict(bits=bits, routes=recover(codes, approx))
    pairs = relation_control(codes)
    print(pairs, flush=True)
    # ex81's batch runner resolves its compiled executable from its own directory.
    old = Path.cwd()
    try:
        os.chdir(HERE.parent / "ex81")
        data = evaluate(sim, programs, report, reconstructed)
    finally:
        os.chdir(old)
    data["pairs"] = pairs
    data.update(raw_bits=RAW_BITS, models=report)
    (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
