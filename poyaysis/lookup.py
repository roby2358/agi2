"""Two successive one-head linear-attention layers over a reporting forest."""

import re
from pathlib import Path

import numpy as np


def parse_reports(text: str) -> dict[str, str]:
    managers = {}
    for sentence in text.split("."):
        if not sentence.strip():
            continue
        match = re.fullmatch(r"(\w+) reports directly to (\w+)", sentence.strip())
        if not match:
            raise ValueError(f"Unsupported fact: {sentence}")
        employee, manager = match.groups()
        if employee in managers and managers[employee] != manager:
            raise ValueError(f"Conflicting managers for {employee}")
        managers[employee] = manager
    return managers


def compiled_hops(query: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first = query @ weight
    return first, first @ weight


def save_heads(managers: dict[str, str], memory: Path, weights: Path) -> None:
    names = sorted(set(managers) | set(managers.values()))
    basis = np.eye(len(names), dtype=np.int32)
    index = dict(zip(names, basis))
    keys = np.array([index[name] for name in managers]).reshape(len(managers), len(names))
    values = np.array([index[name] for name in managers.values()]).reshape(keys.shape)
    np.savez(memory, names=np.array(names, dtype=str), keys=keys, values=values)
    np.savez(weights, names=np.array(names, dtype=str), weight=keys.T @ values)


def trace(path: Path, subject: str) -> tuple[str | None, str | None]:
    """Reload only the chosen artifact. Zero query/output denotes no match."""
    with np.load(path, allow_pickle=False) as head:
        names = head["names"]
        query = (names == subject).astype(np.int32)
        if "weight" in head:
            weight = head["weight"]
            first, second = compiled_hops(query, weight)
        else:
            keys, values = head["keys"], head["values"]
            first = (query @ keys.T) @ values
            second = (first @ keys.T) @ values

    def decode(vector: np.ndarray) -> str | None:
        return str(names[vector.argmax()]) if vector.any() else None

    return decode(first), decode(second)
