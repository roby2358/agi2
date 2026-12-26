"""Cross all nonidentity cyclic assignments of the twelve descriptor groups."""

import json
from semantic import (
    ROOT,
    PAIRS,
    THEMES,
    READ,
    CUE,
    Daughter,
    np,
    torch,
    stimuli,
    paths,
    trace,
    difference,
    summarize,
)


def rotations(m):
    test = m.encode("".join(THEMES))
    d = m.W["descriptors"]
    for offset in range(1, len(THEMES)):
        swapped = d.clone()
        swapped[:, test] = d[:, test].roll(4 * offset, 1)
        yield paths(m, swapped)


def cross(m, ids, target, variants):
    reads = torch.stack([v[target] for _, v in variants])
    bias = m.W["bias"][READ][:, target]
    rows = []
    for embed, _ in variants:
        x = trace(m, embed[ids], None)[:, READ]
        logits = torch.einsum("btd,skd->bstk", x, reads) + bias
        rows.append(
            difference(logits).reshape(len(ids) // 2, len(reads), 2, 3).mean(-1)
        )
    return torch.stack(rows, 1).numpy()


@torch.inference_mode()
def main():
    m = Daughter.load("../ex76")
    variants = list(rotations(m))
    base = stimuli(m, 96)[:, 0].copy()
    rows = []
    for pair in PAIRS:
        base[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        target = m.encode(pair[0][1:] + pair[1][1:])
        rows.append(cross(m, torch.tensor(base.reshape(-1, 22)), target, variants))
    cells = np.stack(rows)
    equal = np.eye(len(variants), dtype=bool)
    aligned = cells[:, :, equal].mean(2)
    broken = cells[:, :, ~equal].mean(2)
    result = dict(
        aligned=summarize(aligned),
        broken=summarize(broken),
        gap=summarize(aligned - broken),
        shifts=cells[:, :, equal].mean((0, 1)).tolist(),
    )
    print({k: v["mean"] for k, v in result.items() if k != "shifts"})
    (ROOT / "alignment.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
