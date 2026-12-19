"""Repeat endpoint randomization with the model and questions fixed."""

from probe import artifact, transform, split, predict
import gzip, json


def measure(model, rows):
    correct = [0, 0]
    for row in rows.values():
        j = len(row) // 2
        choices = list(dict.fromkeys(e[1] for e in row[j:]))[:4]
        if j < 3 or len(choices) < 4:
            continue
        best = predict(model, row[:j], sorted(choices))["recursive"][0][0]
        correct[int(row[j - 1][3] == row[j][3])] += best == choices[0]
    return dict(across=correct[0], within=correct[1])


if __name__ == "__main__":
    model = json.loads(gzip.decompress(artifact.read_bytes()))
    _, _, test = split()
    r = {"original": measure(model, transform(test))}
    for seed in range(51, 71):
        r[str(seed)] = measure(model, transform(test, "edges", seed))
    artifact.with_name("rewired.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r)
