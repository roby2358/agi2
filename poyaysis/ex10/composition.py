"""Leave one domain and all examples of a particular conjunction out."""

import csv
from pathlib import Path

from world import CUES, DOMAINS, learn, propose, world


def run(seed, w):
    names, d, s, t, *_ = world(seed)
    pair = {"regulates", "buffers"}
    bundle = pair | {"regulates directs contains", "buffers supplies stores"}
    for domain in DOMAINS:
        # Donor and target blocks are ordered identically by domain.
        refs = [
            r
            for n, r in zip(names, d, strict=True)
            if n.split("/")[0] != domain and not pair <= r
        ]
        rules = learn(refs)
        ids = [i for i, n in enumerate(names) if n.split("/")[0] == domain]
        found = positive = correct = complete = 0
        for i in ids:
            guess = set(propose(s[i] & set(CUES), rules))
            positive += pair <= t[i]
            found += pair <= guess
            correct += pair <= guess & t[i]
            complete += bundle <= guess & t[i]
        w.writerow([seed, domain, len(refs), positive, found, correct, complete])


if __name__ == "__main__":
    with Path(__file__).with_name("composition.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["seed", "domain", "donors", "positive", "predicted", "correct", "complete"]
        )
        for seed in range(5):
            run(seed, w)
