"""Stress-test the symmetry of the primary comparison and inspect state loss."""

from archive import *


def collision(frame, pair, other):
    a, b = pair
    d = frame[8 * a] + frame[8 * b + other] - frame[8 * b] - frame[8 * a + other]
    return float(np.linalg.norm(d))


def stress():
    result = {}
    for name in ("balanced", "resampled"):
        counts = {}
        for i, (pair, other) in enumerate(product(PAIRS, range(1, 8))):
            x, y = construction(pair, other)
            rng = np.random.default_rng(1110 + i)
            if name == "resampled":
                ix = rng.integers(len(x), size=len(x))
                x, y = x[ix], y[ix]
            for mode, proj in [
                ("similarity", basis(x, None)[:, :8]),
                ("consequence", basis(x, y)[:, :8]),
                ("random", np.linalg.qr(rng.normal(size=(64, 8)))[0]),
            ]:
                rows = examine(pair, other, proj, decoder(x @ proj, y))
                stats = aggregate(rows)
                stats["collapsed"] = int(collision(proj, pair, other) < 1e-9)
                dest = counts.setdefault(mode, dict.fromkeys(stats, 0))
                for k, v in stats.items():
                    dest[k] += v
        result[name] = counts
    print(result)
    (ROOT / "checks.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    stress()
