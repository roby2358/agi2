"""Lower the compiled ex72 literal, binding and Q1 weights into Boolean gates."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ex72.model import Q1, compile_query


def literal_masks(encoder):
    columns = encoder.table.shape[1]
    symbols = {}
    for byte, column in encoder.table.nonzero().tolist():
        assert column not in symbols
        symbols[column] = byte
    gates = []
    for i, row in enumerate(encoder.words):
        cells = row.view(-1, columns).nonzero().tolist()
        assert [x for x, _ in cells] == list(range(int(encoder.lengths[i])))
        terms = [f"(positions(line, {symbols[c]}) >> {pos})" for pos, c in cells]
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
    assert encoder.ranks.tolist() == [
        [4 * k + 1] * 2 + [4 * k + 3] * 5 for k in range(4)
    ]
    assert encoder.key_for_value.tolist() == [[1, 0]] * 2 + [[0, 1]] * 3
    for name, lines in [
        ("literals", literal_masks(encoder)),
        ("readout", readout_masks(query)),
    ]:
        Path(f"cache/{name}.h").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    lower(compile_query(Q1, torch.float32))
