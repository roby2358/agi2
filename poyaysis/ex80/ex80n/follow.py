"""Check whether the delayed preference transfers to synthetic backgrounds."""

from study import CUE, Daughter, LETTER, evaluate, interval, np, torch, json, Path


def summarize(rows):
    full = np.array([r["full"] for r in rows])
    without = np.array([r["no_sound"] for r in rows])
    return {
        key: [interval(col) for col in values.T]
        for key, values in [
            ("full", full),
            ("no_sound", without),
            ("interaction", full - without),
        ]
    }


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../../ex76")
    data = json.loads(Path("results.json").read_text())
    rng = np.random.default_rng(801403)
    base = np.stack(
        [rng.choice(np.flatnonzero(LETTER), CUE + 8, replace=False) for _ in range(160)]
    )
    base[:, 0] = 0
    base[:, CUE - 1] = m.id["，"]
    out = {}
    for name, stop in [("letters", False), ("stop", True)]:
        rows = []
        for original in data["rows"]:
            pair = m.encode(original["chars"])
            r = evaluate(m, base, pair, stop)
            if r:
                del r["histories"]
                rows.append(r)
        subsets = {
            "all": rows,
            "disjoint": [r for r in rows if r["chars"] in data["disjoint"]],
            "same_tone": [r for r in rows if len(set(r["tones"])) == 1],
        }
        out[name] = dict(rows=rows)
        for key, subset in subsets.items():
            summary = summarize(subset)
            out[name][key] = summary
            print(name, key, len(subset), np.round(summary["full"], 4).T)
            print("gap 2 interaction", summary["interaction"][2])
    Path("follow.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
