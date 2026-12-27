"""Compile a bounded lexical language into a causal head and ReLU maps."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax
from tokenizers import Tokenizer

from corpus import BUILD, SPECIAL, START, NL, V, split, words
from experience import steer, witness
from roles import answer
from model import (
    copy_share,
    source_shares,
    vote_logits,
    generation_model,
    recent_window,
)

WIDTH = (V - 1).bit_length()


def tokenizer():
    return Tokenizer.from_file(str(BUILD / "tokens.json"))


def language(tok):
    vocab = sorted({w for poem in split()[0] for w in words(poem)})
    sequences = [tuple(tok.encode(w).ids) for w in vocab]
    legal = {(): set(range(1, len(SPECIAL)))}
    for seq in sequences:
        for i, token in enumerate(seq):
            legal.setdefault(seq[:i], set()).add(token)
    return sequences, legal


def binary(n, bits):
    return ((np.arange(n)[:, None] >> np.arange(bits)) & 1).astype(float)


def compile_head(tok, legal):
    span = max(map(len, legal)) + 1
    if span > 10:
        raise ValueError("Review exponential bit unpacker size before increasing span")
    # The final feature marks word ends and separators, including left padding.
    end = [i < len(SPECIAL) or tok.id_to_token(i).endswith("</w>") for i in range(V)]
    values = np.column_stack([binary(V, WIDTH), end])
    # Constant queries and keys. Relative log bias makes lag zero the low bit.
    attention = softmax(np.arange(span) * np.log(2.0))
    # Reconstruct every bit plane by linear interpolation at integer knots.
    # For each bit, the second differences are the changes of slope at the knots.
    table = binary(2**span, span)
    slopes = np.diff(table, axis=0)
    unpack = np.diff(slopes, axis=0, prepend=np.zeros_like(slopes[:1]))
    # One detector for each legal unfinished prefix. Ignore all older bits.
    match = np.zeros((len(legal), span, WIDTH + 1))
    bias = np.zeros(len(legal))
    for i, prefix in enumerate(legal):
        n = len(prefix)
        required = values[list(reversed(prefix))]
        match[i, :n] = 2 * required - 1
        match[i, n, -1] = 1
        bias[i] = -required.sum()
    edges = np.array(
        [(i, t) for i, options in enumerate(legal.values()) for t in sorted(options)]
    )
    return dict(
        values=values,
        attention=attention,
        unpack=unpack,
        match=match.reshape(len(legal), -1),
        bias=bias,
        edges=edges,
        vocabulary=np.array([tok.id_to_token(i) for i in range(V)]),
    )


class LexicalHead:
    def __init__(self, weights):
        self.values = weights["values"]
        self.attention = weights["attention"]
        self.unpack = weights["unpack"]
        self.match = weights["match"]
        self.bias = weights["bias"]
        edges = weights["edges"]
        self.output = csr_matrix(
            (np.ones(len(edges)), edges.T), shape=(len(self.bias), V)
        ).T

    def features(self, recent):
        # recent is [batch, lag], newest first. No prefix lengths or states.
        packed = self.attention @ self.values[recent]
        knots = np.arange(len(self.unpack))
        hinges = np.maximum(packed[..., None] * len(knots) - knots, 0.0)
        return (hinges @ self.unpack).transpose(0, 2, 1).reshape(len(recent), -1)

    def detect(self, recent):
        return np.maximum(self.features(recent) @ self.match.T + self.bias, 0.0)

    def mask(self, recent):
        states = self.detect(recent)
        if not np.all((states > 0.5).sum(1) == 1):
            raise ValueError("No unique legal prefix at the end of this input")
        return (self.output @ states.T).T > 0.5

    def allowed(self, ids):
        span = len(self.attention)
        recent = list(reversed(ids[-span:]))
        return self.mask(np.array([recent + [START] * (span - len(recent))]))[0]


def load_head(tok):
    with np.load(BUILD / "head.npz") as weights:
        if list(weights["vocabulary"]) != [tok.id_to_token(i) for i in range(V)]:
            raise ValueError("Token IDs changed. Run just cc-build.")
        return LexicalHead(weights)


def votes(history, model, legal, policy="native", odds=1.0):
    """Pool only legal votes. Position selection cannot change total copy weight."""
    ids, model = recent_window(history, model)
    scores, copy, maps = vote_logits(ids[None, :], model, True, True)
    vocab = np.where(legal, scores[0, 0], -np.inf).astype(float)
    sources = np.where(legal[ids], copy[0, 0], -np.inf).astype(float)
    mass = float(copy_share(vocab, sources, odds))
    if policy == "boundary" and ids[-1] < len(SPECIAL):
        marks = ids < len(SPECIAL)
        opener = np.r_[False, marks[:-1]] & ~marks
        sources += np.log(2.0) * (opener.astype(float) - marks)
    shares = source_shares(sources)
    p = softmax(vocab) * (1 - mass)
    np.add.at(p, ids, mass * shares)
    return p, maps, mass, shares


def prompt_read(ids, model, head, experience=True):
    if not experience:
        return None, None
    participant = answer(ids, model)
    if participant is not None and not (
        head.allowed(ids)[participant] and head.values[participant, -1]
    ):
        return None, None
    return participant, witness(ids, model, participant)


def apply_read(p, model, participant, event, previous):
    if participant is not None:
        result = np.zeros_like(p)
        result[participant] = 1
        return result
    return steer(p, model, event, previous)


def draw(
    prompt, model, head, rng, length, policy="native", odds=1.0, *, experience=True
):
    ids = list(prompt)
    participant, event = prompt_read(ids, model, head, experience)
    model = generation_model(model, prompt)
    for step in range(length + len(head.attention)):
        legal = head.allowed(ids)
        p = votes(ids, model, legal, policy, odds)[0]
        p = apply_read(p, model, participant, event, ids[-1])
        participant = None
        scores = np.log(p + 1e-35) + rng.gumbel(size=V)
        token = int(np.argmax(np.where(legal, scores, -np.inf)))
        ids.append(token)
        if token == NL:
            event = None
        if step + 1 >= length and head.values[token, -1]:
            return ids
    raise AssertionError("Unfinished word beyond maximum length")


if __name__ == "__main__":
    tok = tokenizer()
    sequences, legal = language(tok)
    weights = compile_head(tok, legal)
    BUILD.mkdir(exist_ok=True)
    np.savez_compressed(BUILD / "head.npz", **weights)
    print(
        len(sequences),
        "words,",
        len(legal),
        "prefixes,",
        len(weights["edges"]),
        "edges",
    )
