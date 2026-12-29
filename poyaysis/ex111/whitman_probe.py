"""Send both sides through the unchanged production reader."""

import json
import numpy as np
from archive import ROOT, prompt
from compiler import MODEL, words
from model import Model

with np.load(MODEL) as data:
    model = Model(data)
out = []
for delay in (0, 16, 320):
    for reverse in (False, True):
        for who in (0, 1):
            inputs = [
                words(" ".join(prompt((0, 1), 1, s, reverse, delay, who)))
                for s in (False, True)
            ]
            ids = [[model.index.get(w, 0) for w in x] for x in inputs]
            answers = [
                [model.generate(x, 32, seed) for x in inputs]
                for seed in (97, 110, 111, 112)
            ]
            out.append(
                dict(
                    delay=delay,
                    reverse=reverse,
                    who=who,
                    same_ids=ids[0] == ids[1],
                    changed_probabilities=int(
                        np.count_nonzero(model.predict(ids[0]) - model.predict(ids[1]))
                    ),
                    same_answers=sum(a == b for a, b in answers),
                    samples=answers,
                )
            )
unknown = [
    word
    for word in "mara lina key map archive permission".split()
    if word not in model.index
]
print(
    unknown,
    len(out),
    sum(x["same_ids"] for x in out),
    sum(x["same_answers"] for x in out),
)
(ROOT / "whitman.json").write_text(
    json.dumps(dict(unknown=unknown, cases=out), indent=2) + "\n"
)
