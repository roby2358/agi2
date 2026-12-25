"""Post-hoc rank 64 comparison with random spaces of the same dimension."""

import json
from pathlib import Path

from intertwine84 import (
    D,
    DRAWS,
    Daughter,
    assess,
    covariance,
    disjoint,
    final,
    passages,
    states,
    torch,
)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model = Daughter.load("../ex76")
    result = {}
    for name, corpus in [("poems", passages), ("hanzi", disjoint)]:
        fit, ids = corpus(model)
        x, _, update = states(model, fit)
        stats = (*covariance(x), update.mean((0, 1)))
        test = states(model, ids)
        ref = final(model, ids, test[0], test[2])
        rng = torch.Generator().manual_seed(8403)
        result[name] = []
        for i in range(DRAWS):
            u = torch.linalg.qr(torch.randn(D, 64, generator=rng, dtype=x.dtype)).Q
            row = assess(model, u, stats, test, ids, ref)
            result[name].append(row)
            print(name, i, row["skill"], row["capture"], flush=True)
    Path("wide.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
