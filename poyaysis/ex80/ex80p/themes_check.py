"""Reuse pre-existing thematic associations, fixing each host's sound."""

import ast
from itertools import product
from study_meaning import Daughter, inputs, torch, backgrounds, json, Path, np, interval
from relay import measure


def families():
    tree = ast.parse(Path("../themes.py").read_text())
    return next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and n.targets[0].id == "PAIRS"
    )


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../../ex76")
    base = backgrounds(m)
    rows = {}
    for a, b in families():
        cells = {}
        for i, j in product(a, b):
            pair = m.encode(i + j)
            targets = (a.replace(i, ""), b.replace(j, ""))
            _, x, mask = inputs(m, base, pair, targets, False)
            cells[i + j] = measure(m, x, mask)
        means = {
            k: np.mean([r[k] for r in cells.values()])
            for k in next(iter(cells.values()))
        }
        row = dict(
            intact=means["intact"],
            loss={k: means["intact"] - v for k, v in means.items() if k != "intact"},
            cells=cells,
        )
        rows[a + "/" + b] = row
        print(a, b, row["intact"], row["loss"]["00.1"])
    summary = {"intact": interval([r["intact"] for r in rows.values()])}
    for key in ("00.1", "01.1", "10.1", "11.1"):
        summary[key] = interval([r["loss"][key] for r in rows.values()])
    print(summary)
    Path("themes.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
