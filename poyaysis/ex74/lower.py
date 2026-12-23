"""Lower the compiled ex72 literal, binding and Q1 weights into Boolean gates."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ex72.model import Q1, compile_query


def literals(encoder):
    assert encoder.ranks.tolist() == list(range(1, 16, 2))
    assert encoder.key_for_value.tolist() == [[1, 0]] * 2 + [[0, 1]] * 3
    patterns = []
    for row in encoder.words.tolist():
        literal = b'"' + bytes(map(int, row)).rstrip(b"\0")
        assert literal.endswith(b'"') and 0 not in literal
        patterns.append(list(enumerate(literal)))
    return patterns


def literal_masks(encoder):
    gates = []
    for i, pattern in enumerate(literals(encoder)):
        terms = [f"(positions(line, {byte}) >> {pos})" for pos, byte in pattern]
        gates.append(f"matches[{i}] = " + " & ".join(terms) + ";")
    return gates


def readout_masks(query):
    readout = []
    for i, weights in enumerate(query.routing.tolist()):
        assert weights.count(1) == 2 and set(weights) == {0, 1}
        mask = sum(1 << j for j, w in enumerate(weights) if w)
        readout.append(f"totals[{i}] += (bits & {mask}) == {mask};")
    return readout


def lower(model):
    encoder, query = model
    for name, lines in [
        ("literals", literal_masks(encoder)),
        ("readout", readout_masks(query)),
    ]:
        Path(f"cache/{name}.h").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    lower(compile_query(Q1, torch.float32))
