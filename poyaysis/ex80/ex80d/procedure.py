"""One append-only history per poem. Each step returns a candidate ledger."""

from dataclasses import dataclass
import numpy as np
from constants import D, T, V


def normalize(x):
    return x / np.sqrt(x @ x / D + 1e-6)


def shares(scores):
    w = np.exp(scores - scores.max())
    return w / w.sum()


def revise(state, routes):
    recognize, write = routes
    return state + write @ np.maximum(0, recognize @ normalize(state))


@dataclass
class Ledger:
    proposal: np.ndarray
    correction: np.ndarray
    topic: np.ndarray
    copied: np.ndarray
    fallback: bool

    def probabilities(self):
        # Merge repeated historical occurrences in probability space.
        vocab = self.proposal + self.correction + self.topic
        return shares(np.logaddexp(vocab, self.copied))


class Poem:
    def __init__(self, book):
        self.b = book
        self.n = 0
        self.ids = np.full(T + 2, V, dtype=int)
        self.start = np.full(T, -1, dtype=int)
        self.slot = np.zeros(T, dtype=int)
        self.compact = np.empty((T, 65))
        self.normal = np.empty((T, D))

    def append(self, c):
        if self.n == T or not 0 <= c < V:
            raise ValueError(
                "Expected a known character within the 128-character window"
            )
        t = self.n
        self.ids[t] = c
        self.n += 1
        self.start[t] = t if c in self.b.stops else self.start[t - 1]
        self.slot[t] = t - self.start[t]
        topic, evidence = self.recent_topic()
        proposal = revise(self.b.identity[c] + self.retrieve(), self.b.routes[0])
        refined = revise(proposal + self.refine(proposal), self.b.routes[1])
        self.normal[t] = normalize(refined)
        early = normalize(proposal)
        scores = self.b.express @ early + self.b.bias[t]
        correction = self.b.express @ (self.normal[t] - early)
        fallback = t >= 2 and self.ids[t - 2] == self.ids[t - 1] == c
        copy = self.learned_copy() if fallback else self.rule_copy(topic, evidence)
        copied = np.full(V, -np.inf)
        np.logaddexp.at(copied, self.ids[: self.n], copy + self.b.lag[2, t, : self.n])
        return Ledger(scores, correction, self.b.theme[topic], copied, fallback)

    def recent_topic(self):
        weight = np.zeros(16, dtype=int)
        winner, best = 16, 0
        for age, c in enumerate(self.ids[: self.n][::-1][:8]):
            if c in self.b.ignore:
                continue
            g = self.b.topic[c]
            weight[g] += 8 - age
            if weight[g] > best:
                winner, best = g, weight[g]
        return winner, weight

    def retrieve(self):
        # Recent evidence is literal. Older evidence uses group and identity rules.
        n = self.n
        ids = self.ids[:n]
        q = ids[-1]
        age = np.arange(n - 1, -1, -1)
        group = self.b.group
        rule = 2 * (16 * group[q] + group[ids]) + (q == ids)
        slots = (2 * n - 1) // 4
        total = np.zeros(D)
        for i, m in enumerate(self.b.memory):
            score = np.where(2 * age < slots, m.curr[q, ids], m.right[rule])
            score[1:] += np.where(
                2 * age[1:] + 1 < slots, m.prev[q, ids[:-1]], m.left[rule[:-1]]
            )
            w = shares(score + self.b.lag[i, n - 1, :n])
            cut = n - n // 4
            total += w[:cut] @ m.approx[ids[:cut]] + w[cut:] @ m.literal[ids[cut:]]
        return total

    def refine(self, proposal):
        n = self.n
        basis = self.b.basis
        z = np.append(basis[:64] @ proposal, 1.0)
        self.compact[n - 1] = z / np.sqrt(
            (z[:-1] @ z[:-1] + basis[-1] @ basis[-1]) / D + 1e-6
        )
        history = self.compact[:n]
        change = np.zeros(64)
        for i, (prior, current, write) in enumerate(self.b.context):
            scores = history @ (current @ history[-1])
            scores[1:] += history[:-1] @ (prior @ history[-1])
            # Average the records before applying the linear write.
            change += write @ (shares(scores + self.b.lag[i, n - 1, :n]) @ history)
        return self.b.restore + change @ basis[:64]

    def learned_copy(self):
        history = self.normal[: self.n]
        query = self.b.query @ history[-1]
        scores = history @ (self.b.key[64:].T @ query[64:])
        scores[1:] += history[:-1] @ (self.b.key[:64].T @ query[:64])
        return scores / np.sqrt(D)

    def rule_copy(self, topic, evidence):
        # Score each historical occurrence as a possible successor.
        t = self.n - 1
        j = np.arange(self.n)
        ids = self.ids
        c, prior, older = (
            ids[j],
            ids[j - 1],
            ids[j - 2],
        )  # two reserved sentinels at the end
        q, prev = ids[t], ids[t - 1]
        group = self.b.group
        matches = np.zeros(self.n, dtype=int)
        for k in range(3):
            valid = j > k
            matches[valid] += (matches[valid] == k) & (
                ids[t - k] == ids[j[valid] - 1 - k]
            )
        predicted = self.slot[t] + 1
        earlier = self.start[j] < self.start[t]
        g = self.b.topic[c]
        fields = [
            0,
            (q == prior).astype(int),
            (group[q] == group[prior]).astype(int),
            group[q] * 17 + group[prior],
            group[q] * 17 + group[c],
            matches * 8 + 4 * (q == c) + 2 * (j == t) + (j == 0),
            group[prev] * 17 + group[older],
            q,
            prior,
            c,
            q * (V + 1) + prior,
            q * V + c,
            prior * V + c,
            t - j + T * matches,
            matches * V + c,
            matches * V + q,
            prev * V + q,
            prev * (V + 1) + older,
            prev * V + c,
            older * V + c,
            min(self.slot[t], 4) * 5 + np.minimum(self.slot[j], 4),
            predicted * (earlier & (predicted <= 3) & (self.slot[j] == predicted)),
            (earlier & (predicted > 3) & (self.slot[j] == 1)).astype(int),
            topic * 16 + g,
            g * 4 + np.digitize(evidence[g], [1, 5, 9]),
        ]
        return sum(table[key] for table, key in zip(self.b.rules, fields, strict=True))
