import json
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from models import CACHE, HERE, NAMES, SEEDS, Batch, engine, np, pick
from models import TOK as TOK


def prompts():
    return [
        json.loads(line) for line in (HERE / "prompts.jsonl").read_text().splitlines()
    ]


def pack(ids):
    return np.asarray(ids, dtype=">u2").tobytes()


class Markov:
    def __init__(self, stories, order):
        self.order = order

        def entries(row):
            b = pack(row[::-1])
            for i, y in enumerate(reversed(row)):
                yield b[2 * i + 2 : 2 * (i + 1 + order)], y

        pairs = sorted(pair for row in stories for pair in entries(row))
        self.keys = [p[0] for p in pairs]
        self.values = np.array([p[1] for p in pairs])

    @lru_cache(4096)
    def counts(self, key):
        a = bisect_left(self.keys, key)
        b = bisect_left(self.keys, key + b"\xff")
        return np.bincount(self.values[a:b], minlength=2048)

    def predict(self, ids):
        key = pack(ids[-self.order :][::-1])
        i = bisect_left(self.keys, key)
        left = self.keys[i - 1] if i else b""
        right = self.keys[i] if i < len(self.keys) else b""
        n = 0
        while n < len(key) and (
            left.startswith(key[: n + 2]) or right.startswith(key[: n + 2])
        ):
            n += 2
        return self.counts(key[:n])

    def scores(self, rows):
        return np.stack([self.predict(row) for row in rows])

    def logits(self, scores):
        with np.errstate(divide="ignore"):
            return np.log(scores)


class Ridge:
    def __init__(self, name, seed):
        self.permutation = None
        if name == "shuffle":
            self.permutation = np.random.default_rng([75, seed]).permutation(
                len(engine.X)
            )
        with np.load(CACHE / f"{name}{seed}.npz") as f:
            self.heads = json.loads(str(f["heads"]))
            self.w = f["w"]
        if self.permutation is not None:
            for h in self.heads:
                h["source"] = self.permutation[h["source"]].tolist()

    def scores(self, rows):
        n = min(len(rows[0]), 16)
        batch = Batch(
            [(i, np.array(row[-n:] + [0], dtype="i")) for i, row in enumerate(rows)]
        )
        if self.permutation is not None:
            # Reindex both operands of each Gram lookup, leaving output IDs intact.
            batch.ids = self.permutation[batch.ids].astype("i")
            batch.z[:, 1:] = engine.X[batch.ids]
        return batch.features(self.heads)[n - 1 :: n] @ self.w

    def logits(self, scores):
        return scores


def load(name, seed):
    if name in ("one", "suffix"):
        stories = json.loads((CACHE / "sources.json").read_bytes())
        return Markov(list(stories.values())[:5000], 1 if name == "one" else 16)
    return Ridge(name, seed)


def distribution(x, t):
    weights = np.exp((x - x.max(1, keepdims=True)) / t)
    p = weights / weights.sum(1, keepdims=True)
    h = -(p * np.log2(np.maximum(p, 1e-300))).sum(1)
    return p, h


def calibrate(job):
    name, seed = job
    model = load(name, seed)
    scores = model.scores([p["prompt"] for p in prompts()[:100]])
    logits = model.logits(scores)
    return logits


def tune(x, target):
    lo, hi = 1e-7, 1e6
    for _ in range(40):
        t = (lo * hi) ** 0.5
        _, h = distribution(x, t)
        if h.mean() < target:
            lo = t
        else:
            hi = t
    return dict(temperature=t, bits=h.mean(), target=target)


def generate(model, rows, mode, t, seed):
    rng = np.random.default_rng(seed)
    lengths = len(rows[0])
    history = [r.copy() for r in rows]
    bits = np.zeros(len(rows))
    forced = np.zeros(len(rows))
    for j in range(64):
        scores = model.scores(history)
        forced += (scores > 0).sum(1) == 1 if isinstance(model, Markov) else False
        if j == 0:
            top = scores.argmax(1).tolist()
        if mode == "sample":
            p, h = distribution(model.logits(scores), t)
            bits += h
            tokens = (np.cumsum(p, axis=1) < rng.random((len(rows), 1))).sum(1)
        elif mode == "penalty":
            tokens = [pick(s, r, 4) for s, r in zip(scores, history)]
        else:
            tokens = scores.argmax(1)
        for row, y in zip(history, tokens):
            row.append(int(y))
    return [
        dict(ids=r[lengths:], bits=b / 64, forced=f / 64, top=y)
        for r, b, f, y in zip(history, bits, forced, top)
    ]


def run(job):
    name, seed, settings = job
    model = load(name, seed)
    rows = [p["prompt"] for p in prompts()[100:]]
    for mode in ("greedy", "penalty", "sample"):
        output = generate(model, rows, mode, settings["temperature"], seed)
        (CACHE / f"{name}{seed}_{mode}.json").write_text(json.dumps(output))
        print(name, seed, mode, np.mean([r["bits"] for r in output]), flush=True)


def main():
    jobs = [(name, seed) for name in NAMES for seed in SEEDS]
    with ProcessPoolExecutor(6) as pool:
        x = list(pool.map(calibrate, jobs))
    low = max(distribution(a, 1e-7)[1].mean() for a in x)
    high = min(distribution(a, 1e6)[1].mean() for a in x)
    assert low < high, (low, high)
    settings = [tune(a, (low + high) / 2) for a in x]
    (HERE / "settings.json").write_text(
        json.dumps({f"{n}{s}": v for (n, s), v in zip(jobs, settings)}, indent=2)
    )
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run, [(n, s, v) for (n, s), v in zip(jobs, settings)]))


if __name__ == "__main__":
    main()
