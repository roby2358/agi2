"""Which of four predicates from the same story actually came next?"""

from predict import predict, split, transform, fit, controls
from collections import Counter
import json
from pathlib import Path


def challenge(model, rows):
    hits = Counter()
    example = None
    for i, row in rows.items():
        j = len(row) // 2
        choices = list(dict.fromkeys(e[1] for e in row[j:]))[:4]
        if j < 3 or len(choices) < 4:
            continue
        truth = choices[0]
        out = predict(model, row[:j], sorted(choices))
        hits["total"] += 1
        for m, (best, _) in out.items():
            hits[m] += best[0] == truth
        best, used = out["recursive"]
        if used and truth == best[0] and truth != out["frequency"][0][0]:
            k = used[-1]
            witness = model["table"][k].get(truth)
            if witness and (example is None or len(used) > example["depth"]):
                example = dict(
                    story=i,
                    index=j,
                    depth=len(used),
                    prefix=row[j - 3 : j],
                    actual=truth,
                    ranking=best + [next(v for v in choices if v not in best)],
                    context=k,
                    count_story_index=witness,
                )
    return dict(hits=hits, example=example)


if __name__ == "__main__":
    train, _, test = split()
    results = {
        m: challenge(fit(transform(train, m)), transform(test)) for m in controls
    }
    print(results["original"])
    Path(__file__).with_name("choices.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
