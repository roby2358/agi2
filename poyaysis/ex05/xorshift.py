"""Reference Xorshift32 PRNG and hex-nibble tokenization helpers.

Marsaglia (2003) 32-bit Xorshift:
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5)  & 0xFFFFFFFF

Each 32-bit unsigned integer is tokenized as 8 big-endian hex nibbles (vocab 0..15),
so a seed like 0xDEADBEEF becomes [13, 14, 10, 13, 11, 14, 14, 15] ("deadbeef").
"""

from __future__ import annotations

from typing import List, Sequence

MASK32 = 0xFFFFFFFF
HEX_CHARS = "0123456789abcdef"
VOCAB_SIZE = 16
NIBBLES_PER_STATE = 8


def xorshift32(x: int) -> int:
    """Single step of Marsaglia's Xorshift32 on an unsigned 32-bit integer."""
    x &= MASK32
    x ^= (x << 13) & MASK32
    x ^= (x >> 17) & MASK32
    x ^= (x << 5) & MASK32
    return x & MASK32


def xorshift32_sequence(seed: int, n_states: int) -> List[int]:
    """Return [seed, step(seed), step^2(seed), ...] of length n_states + 1."""
    x = seed & MASK32
    if x == 0:
        raise ValueError("Xorshift32 seed must be non-zero (0 is a fixed point).")
    out = [x]
    for _ in range(n_states):
        x = xorshift32(x)
        out.append(x)
    return out


def int_to_nibbles(x: int) -> List[int]:
    """Encode a 32-bit unsigned int as 8 big-endian hex nibble tokens (0..15)."""
    x &= MASK32
    return [(x >> (28 - 4 * i)) & 0xF for i in range(NIBBLES_PER_STATE)]


def nibbles_to_int(nibbles: Sequence[int]) -> int:
    """Decode 8 big-endian hex nibble tokens (0..15) into a 32-bit unsigned int."""
    if len(nibbles) != NIBBLES_PER_STATE:
        raise ValueError(f"Expected {NIBBLES_PER_STATE} nibbles, got {len(nibbles)}")
    val = 0
    for n in nibbles:
        if not (0 <= int(n) < VOCAB_SIZE):
            raise ValueError(f"Nibble out of range: {n}")
        val = (val << 4) | int(n)
    return val & MASK32


def parse_seed(seed: str | int) -> int:
    """Parse a hex string (with or without 0x) or integer into a non-zero uint32."""
    if isinstance(seed, int):
        val = seed & MASK32
    else:
        s = seed.strip().lower().replace("_", "").replace(" ", "")
        if s.startswith("0x"):
            s = s[2:]
        if not s:
            raise ValueError("Empty seed string.")
        val = int(s, 16) & MASK32
    if val == 0:
        raise ValueError("Xorshift32 seed must be non-zero.")
    return val


def int_to_hex(x: int) -> str:
    """Format a 32-bit unsigned int as an 8-character lowercase hex string."""
    return f"{x & MASK32:08x}"


def hex_to_tokens(hex_str: str) -> List[int]:
    """Convert a hex string (ignoring whitespace and optional 0x) into nibble tokens."""
    s = hex_str.strip().lower().replace("_", "").replace(" ", "")
    if s.startswith("0x"):
        s = s[2:]
    return [int(ch, 16) for ch in s]


def tokens_to_hex(tokens: Sequence[int]) -> str:
    """Convert nibble tokens (0..15) into a lowercase hex string."""
    return "".join(HEX_CHARS[int(t)] for t in tokens)


def states_to_tokens(states: Sequence[int]) -> List[int]:
    """Flatten a sequence of uint32 states into 8 * len(states) nibble tokens."""
    out: List[int] = []
    for s in states:
        out.extend(int_to_nibbles(s))
    return out


def tokens_to_states(tokens: Sequence[int]) -> List[int]:
    """Group a token stream (length divisible by 8) into uint32 states."""
    if len(tokens) % NIBBLES_PER_STATE != 0:
        raise ValueError(
            f"Token length {len(tokens)} is not a multiple of {NIBBLES_PER_STATE}."
        )
    return [
        nibbles_to_int(tokens[i : i + NIBBLES_PER_STATE])
        for i in range(0, len(tokens), NIBBLES_PER_STATE)
    ]
