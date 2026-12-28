"""Vocabulary forecasts and prefix-only reads."""

import numpy as np

WINDOW = 257
# Pointer, direct and follow-up at the latest cue, then at the previous cue.
ROUTED = np.array([0.10, 0.06, 0.01, 0.01, 0.01])


def routes(x, lag, size):
    """Follow complete earlier edges. Missing second links abstain."""
    empty = np.zeros(size)
    if len(x) <= lag + 1 or not x[-lag]:
        return empty, empty
    a, b = x[: -lag - 1], x[1:-lag]
    valid = (a != 0) & (b != 0)
    a, b = a[valid], b[valid]
    degree = np.bincount(a, minlength=size)
    first = np.bincount(b[a == x[-lag]], minlength=size) / max(1, degree[x[-lag]])
    second = np.bincount(b, weights=first[a] / degree[a], minlength=size)
    return first, second


def combine(base, reads, weights):
    vote = weights @ reads
    return (1 - vote.sum()) * base + vote


class Invention:
    """Reallocate only the routed probability reserved for unseen words."""

    def __init__(self, bank):
        if "pairs" not in bank or "triples" not in bank:
            raise SystemExit("Missing successor tables. Run just build again.")
        self.prior = 32 * bank["prior"]
        self.prior[0] = 0
        self.pairs = {}
        self.triples = {}
        for a, b, n in bank["pairs"]:
            if b:
                self.pairs.setdefault(a, {})[b] = n
        for a, b, c, n in bank["triples"]:
            self.triples.setdefault((a, b), {})[c] = n
        # The final pair of band factors addresses lags 1–64.
        width = bank["lag"].shape[-1]
        q, k = np.split(bank["embedding"] @ bank["bands"][:, -2 * width :], 2, axis=1)
        self.topic = (q @ k.T / np.sqrt(width)).astype("f")

    def apply(self, prefix, base, routed):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        if not len(x):
            return routed.copy()
        seen = np.unique(x)
        mass = 1 - routed[seen].sum()
        if mass <= 0 or len(seen[seen != 0]) == len(base) - 1:
            return routed.copy()
        context = x[-64:-4]
        lift = self.topic[context].mean(0) if len(context) else 0
        long = base**0.6 * np.exp(lift)
        local = self.prior.copy()
        for word, count in self.pairs.get(x[-1], {}).items():
            local[word] += count
        local[seen] = long[seen] = 0
        unseen = 0.5 * (local / local.sum() + long / long.sum())

        suffix = np.zeros_like(base)
        for word, count in self.triples.get(tuple(x[-2:]), {}).items():
            suffix[word] = count
        suffix[seen] = 0
        support = suffix.sum()
        if support:
            weight = min(0.25, support / (support + 32))
            unseen = (1 - weight) * unseen + weight * suffix / support
        result = mass * unseen
        result[seen] = routed[seen]
        return result


class Model:
    def __init__(self, bank):
        self.terms = bank["terms"]
        self.index = dict(zip(self.terms, range(len(self.terms))))
        self.logp = np.log(bank["prior"])
        self.logp[0] = -np.inf
        qk = bank["embedding"] @ bank["lag"]
        self.lags = [(q @ k.T / np.sqrt(q.shape[1])).astype("f") for q, k in qk]
        q = qk[0, 0]
        self.unit = q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-12)
        self.calibrated = bank["weights"]
        self.invention = Invention(bank)

    def pointer(self, x):
        if not len(x) or not x[-1]:
            return np.zeros(len(self.terms))
        cue = x[-1]
        score = 0.5 * self.lags[0][cue, x]
        score[1:] += 2 * (self.unit[x[:-1]] @ self.unit[cue]) * (x[:-1] != 0)
        score[x == 0] = -np.inf
        vote = np.exp(score - score.max()) / np.sqrt(np.arange(len(x), 0, -1))
        return np.bincount(x, weights=vote / vote.sum(), minlength=len(self.terms))

    def inspect(self, prefix):
        x = np.asarray(prefix[-WINDOW:], dtype=int)
        score = self.logp.copy()
        for k, token in enumerate(x[::-1][:4]):
            score += self.lags[k][token] / (k + 1)
        base = np.exp(score - score.max())
        reads = np.array(
            [self.pointer(x), *routes(x, 1, len(score)), *routes(x, 2, len(score))]
        )
        return base / base.sum(), reads

    def predict(self, prefix):
        base, reads = self.inspect(prefix)
        return self.invention.apply(prefix, base, combine(base, reads, ROUTED))

    def generate(self, prompt, length, seed):
        rng = np.random.default_rng(seed)
        ids = [self.index.get(w, 0) for w in prompt]
        for _ in range(length):
            p = self.predict(ids)
            # Sampling policy only. Keep repeated words possible.
            p[ids[-8:]] *= 0.5
            top = np.argsort(-p, kind="stable")[:32]
            ids.append(rng.choice(top, p=p[top] / p[top].sum()))
        return " ".join(self.terms[ids[len(prompt) :]])


def cases(rows):
    for row in rows:
        for i in range(1, len(row)):
            if row[i]:
                yield row[max(0, i - WINDOW) : i], row[i]


def allocations(model, rows):
    """One linear solve for mixture weights minimizing squared probability error."""
    gram = np.zeros((5, 5))
    rhs = np.zeros(5)
    for prefix, target in cases(rows):
        base, reads = model.inspect(prefix)
        delta = reads - reads.sum(1, keepdims=True) * base
        gram += delta @ delta.T
        rhs += delta[:, target] - delta @ base
    weights = np.linalg.lstsq(gram, rhs, rcond=None)[0].clip(0)
    return weights / max(1, weights.sum())
