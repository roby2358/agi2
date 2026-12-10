"""Fixed relative-position attention and ReLU grammar detectors for reporting queries."""

import re
from dataclasses import dataclass

import numpy as np

from lookup import compiled_hops

# Patterns end at their readout position. The initial period is a boundary;
# * accepts a word and preserves its identity in a separate copy channel.
PATTERNS = [
    ". * reports directly to * .",
    ". Who is one hop above * ?",
    ". Who is two hops above * ?",
    ". Does * report directly to * ?",
    ". Does * report up the chain to * ?",
]
FACT, ONE, TWO, DIRECT, CHAIN = range(len(PATTERNS))
RULES = [pattern.split() for pattern in PATTERNS]
FEATURES = sorted(set().union(*RULES))
WIDTH = max(map(len, RULES))


def grammar_weights() -> tuple[np.ndarray, np.ndarray]:
    weights = np.zeros((WIDTH, len(FEATURES), len(RULES)), dtype=int)
    for rule, pattern in enumerate(RULES):
        for offset, symbol in enumerate(reversed(pattern)):
            weights[offset, FEATURES.index(symbol), rule] = 1
    biases = 1 - np.array(list(map(len, RULES)))
    return weights, biases


WEIGHTS, BIASES = grammar_weights()


def role_offset(rule: int, role: int) -> int:
    """Position of an entity slot, counted back from the end of the rule."""
    positions = [i for i, symbol in enumerate(RULES[rule]) if symbol == "*"]
    return len(RULES[rule]) - 1 - positions[role]


def attend_back(values: np.ndarray, offset: int) -> np.ndarray:
    """Exact masked attention: row i can attend only to row i-offset."""
    if offset == 0:
        return values
    result = np.zeros_like(values)
    result[offset:] = values[:-offset]
    return result


@dataclass
class ReportingState:
    weight: np.ndarray
    subject: np.ndarray
    target: np.ndarray
    vocab: np.ndarray
    rule: int


def encode_reporting(facts: str, question: str) -> ReportingState:
    # Tokenization only separates words and punctuation. No roles are assigned here.
    fact_tokens = re.findall(r"\w+|[^\w\s]", facts)
    tokens = [".", *fact_tokens, *re.findall(r"\w+|[^\w\s]", question)]
    words = np.array([bool(re.fullmatch(r"\w+", token)) for token in tokens])
    features = np.array([[token == f for f in FEATURES] for token in tokens], dtype=int)
    features[:, FEATURES.index("*")] = words

    # A fixed feed-forward projection of the concatenated positional heads,
    # followed by ReLU. A rule fires iff every required feature is present.
    scores = sum(attend_back(features, d) @ WEIGHTS[d] for d in range(WIDTH))
    gates = np.maximum(0, scores + BIASES)
    boundary = len(fact_tokens)
    fact_gate = gates[:boundary + 1, FACT]
    question_gate = gates[-1].copy()
    question_gate[FACT] = 0
    if fact_gate.sum() * (len(RULES[FACT]) - 1) != boundary:
        raise ValueError("Unsupported reporting fact")
    lengths = np.array(list(map(len, RULES))) - 1
    if question_gate.sum() != 1 or question_gate @ lengths != len(tokens) - boundary - 1:
        raise ValueError("Unsupported reporting question")

    # Copy-channel coordinates are shared by all mentions of the same word.
    vocab, ids = np.unique(tokens, return_inverse=True)
    copies = np.eye(len(vocab), dtype=int)[ids]
    keys = attend_back(copies, role_offset(FACT, 0))[:boundary + 1] * fact_gate[:, None]
    values = attend_back(copies, role_offset(FACT, 1))[:boundary + 1]
    weight = np.minimum(keys.T @ values, 1)
    if np.any(weight.sum(axis=1) > 1):
        raise ValueError("Conflicting managers")

    subject = sum(
        question_gate[rule] * attend_back(copies, role_offset(rule, 0))[-1]
        for rule in (ONE, TWO, DIRECT, CHAIN)
    )
    rule = int(question_gate.argmax())
    target = copies[-1 - role_offset(rule, -1)]
    return ReportingState(weight, subject, target, vocab, rule)


def answer_reporting(facts: str, question: str) -> str:
    state = encode_reporting(facts, question)
    first, second = compiled_hops(state.subject, state.weight)
    if state.rule in (DIRECT, CHAIN):
        reachable = first + second if state.rule == CHAIN else first
        return "yes" if reachable @ state.target else "no"
    result = first if state.rule == ONE else second
    return str(state.vocab[result.argmax()]) if result.any() else "unknown"
