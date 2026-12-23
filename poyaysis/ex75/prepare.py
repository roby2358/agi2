import json
import random
import re
from pathlib import Path

from models import CACHE, HERE, SEEDS, TOK


def prepare():
    rows = json.loads((HERE.parents[1] / "samples/data00.json").read_bytes())

    def read(path):
        return json.loads((HERE.parent / path).read_bytes())

    first = read("ex59/scale5000/registry.json")["source_rows"]
    train = read("ex71/splits.json")["train"]
    used = set(first)
    for ex in (62, 63, 66, 67, 70, 71):
        for group in read(f"ex{ex}/splits.json").values():
            used.update(group)
    seen = {rows[i]["story"].strip() for i in used}
    sources = {i: TOK.encode(rows[i]["story"]).ids for i in train + first}
    assert all(
        sources[i] == list(map(int, line.split()))
        for i, line in zip(
            train,
            (HERE.parent / "ex71/cache/data.txt").read_text().splitlines(),
            strict=False,
        )
    )
    (CACHE / "sources.json").write_text(json.dumps(sources))
    rng = random.Random(75)
    prompts = []
    for i in rng.sample(range(len(rows)), len(rows)):
        text = rows[i]["story"]
        if text.strip() in seen:
            continue
        inside = len(prompts) % 2
        starts = (
            [m.end() for m in re.finditer(r'[.!?]["”]?\s+(?=[A-Z])', text)]
            if inside
            else [0]
        )
        rng.shuffle(starts)
        for j in starts:
            ids = TOK.encode(text[j:]).ids
            if len(ids) < 80 or "�" in TOK.decode(ids[:16]) + TOK.decode(ids[16:80]):
                continue
            prompts.append(
                dict(
                    row=i,
                    start=j,
                    kind="inside" if inside else "opening",
                    prompt=ids[:16],
                    actual=ids[16:80],
                )
            )
            seen.add(text.strip())
            break
        if len(prompts) == 600:
            break
    assert len(prompts) == 600
    Path("prompts.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
    plan = []
    for k in (0, 1):
        indices = rng.sample(range(k, 500, 2), 66)
        for j, i in enumerate(indices):
            labels = ["F" if j < 60 else "actual", "suffix"]
            rng.shuffle(labels)
            plan.append([i, SEEDS[j % 3], *labels])
    rng.shuffle(plan)
    Path("key.json").write_text(json.dumps(plan) + "\n")


if __name__ == "__main__":
    prepare()
