"""Create an indexed stream, independent of the measured discovery process."""

import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer


def prepare_excluding(previous):
    root = Path(__file__).resolve().parents[1]
    tok = Tokenizer.from_file(str(root / "ex59/scale5000/bpe.json"))
    rows = json.loads((root.parent / "samples/data00.json").read_bytes())
    unique = {r["story"]: i for i, r in enumerate(rows) if r["story"].strip()}
    rng = np.random.default_rng(59)
    first = set(rng.choice(list(unique.values()), 500, replace=False))
    ids = (
        list(first)
        + rng.permutation([i for i in unique.values() if i not in first]).tolist()
    )
    old = set(ids[:10000])
    for ex in (62, 63, 66, 67):
        for group in json.loads((root / f"ex{ex}/splits.json").read_text()).values():
            assert set(group) <= old
    for ex in previous:
        for group in json.loads((root / f"ex{ex}/splits.json").read_text()).values():
            old.update(group)
    used = {rows[i]["story"].strip() for i in old}
    chosen = []
    with open("cache/data.txt", "w") as f:
        for i in ids[10000:]:
            text = rows[i]["story"]
            if text.strip() in used:
                continue
            used.add(text.strip())
            chosen.append(i)
            print(*tok.encode(text).ids, file=f)
            if len(chosen) == 5500:
                break
    assert len(chosen) == 5500
    Path("splits.json").write_text(
        json.dumps({"train": chosen[:5000], "test": chosen[5000:]}) + "\n"
    )


if __name__ == "__main__":
    prepare_excluding([])
