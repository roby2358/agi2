"""Build role vectors, reload the compiled weights and evaluate held-out types."""

import json
import re
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

from heads import HERE, Reader, compile_heads, unit


def features(words, counts, columns):
    rows = np.zeros((len(words), len(columns)), dtype="f")
    for i, word in enumerate(words):
        for feature, count in counts.get(word, {}).items():
            rows[i, columns.get(feature, len(columns) - 1)] += count
    return unit(np.sqrt(rows))


def compile_model(counts):
    tokenizer = Tokenizer.from_file(str(HERE / "bpe.json"))
    totals = Counter()
    for row in counts["train"].values():
        totals.update(row)
    columns = {key: i for i, (key, _) in enumerate(totals.most_common(1023))}
    columns["other"] = len(columns)
    words = sorted(counts["train"])
    train = features(words, counts["train"], columns)
    mean = train.mean(axis=0)
    centered = train - mean
    _, directions = np.linalg.eigh(centered.T @ centered)
    projection = directions[:, -128:]
    geometry = unit(centered @ projection)
    model = compile_heads(tokenizer, words, geometry)
    np.savez_compressed(HERE / "model.npz", **model)
    test = features(words, counts["test"], columns)
    return unit((test - mean) @ projection)


def contexts(tokenizer, test):
    """First occurrence of each test spelling in a real held-out passage."""
    remaining = set(test)
    data = json.loads((HERE.parents[1] / "samples/data00.json").read_text())
    for item in data[80000:]:
        text = item["story"].lower()
        if not remaining.intersection(re.findall("[a-z]+", text)):
            continue
        encoded = tokenizer.encode(text)
        ends, names = [], []
        word_ids = encoded.word_ids
        for i, token in enumerate(encoded.tokens):
            if not token.endswith("</w>"):
                continue
            left, right = encoded.word_to_chars(word_ids[i])
            word = text[left:right]
            if word in remaining:
                ends.append(i)
                names.append(word)
                remaining.remove(word)
        if ends:
            ids = encoded.ids
            if len(ids) <= 1024:
                yield ids, ends, names
            else:
                for end, name in zip(ends, names):
                    prefix = ids[max(0, end - 1023) : end + 1]
                    yield prefix, [len(prefix) - 1], [name]
    if remaining:
        print("No standalone BPE occurrence:", sorted(remaining))


def collect(reader, counts):
    # Pack whole stories into windows. Each scored position retains its prefix.
    inputs, positions, names, outputs = [], [], [], []
    for ids, ends, words in contexts(reader.tokenizer, counts["test"]):
        if len(inputs) + len(ids) > 1024:
            outputs.append(reader.forward(inputs, np.array(positions)))
            inputs, positions = [], []
        assert len(ids) <= 1024
        positions.extend(len(inputs) + end for end in ends)
        inputs.extend(ids)
        names.extend(words)
    outputs.append(reader.forward(inputs, np.array(positions)))
    return names, np.concatenate(outputs)


def role_score(predicted, reference):
    # Compare each target with every other held-out profile of the same length.
    similarity = unit(predicted) @ reference.T
    own = similarity.diagonal()[:, None]
    delta = own - similarity
    off = ~np.eye(len(reference), dtype=bool)
    return dict(
        types=len(reference),
        own=float(own.mean()),
        other=float(similarity[off].mean()),
        wins=float(((delta > 1e-6) + 0.5 * (abs(delta) <= 1e-6))[off].mean()),
    )


def evaluate(counts, reference):
    reader = Reader()
    names, outputs = collect(reader, counts)
    index = reader.index
    targets = np.array([index.get(word, -1) for word in names])
    lengths = np.array([len(reader.tokenizer.encode(word).ids) for word in names])
    results = dict(
        stories=counts["sizes"], units=len(reader.labels), test_types=len(names)
    )
    # A compositional control. Average other word profiles using each piece.
    sums = np.zeros((8192, 128), dtype="f")
    for word, vector in zip(reader.words, reader.geometry):
        sums[list(set(reader.tokenizer.encode(word).ids))] += vector
    for length in (1, 2, 3):
        mask = (lengths == length) & (targets >= 0)
        ids = targets[mask]
        subset = outputs[mask]
        row = results[str(length)] = dict(known=len(ids))
        if length > 1:
            for heads in range(1, 4):
                active, vectors = reader.decode(subset, heads)
                unique = (active > 0).sum(axis=1) == 1
                right = reader.labels[active.argmax(axis=1)] == ids
                row[f"unique_{heads}"] = int((unique & right).sum())
        else:
            vectors = subset[:, 320:448]
        row["max_error"] = float(abs(vectors - reader.geometry[ids]).max())
        row["compiled"] = role_score(vectors, reference[ids])
        if length > 1:
            pooled = []
            for i in ids:
                pieces = reader.tokenizer.encode(reader.words[i]).ids
                pooled.append(unit(sums[pieces] - reader.geometry[i]).mean(axis=0))
            row["other_words_sharing_pieces"] = role_score(
                np.array(pooled), reference[ids]
            )
    reject = (targets < 0) | (lengths > 3)
    active, vectors = reader.decode(outputs[reject])
    results["outside"] = dict(
        types=int(reject.sum()), fired=int(vectors.any(axis=1).sum())
    )
    pairs = "dog cat,king queen,prince princess,boy girl,mother father,brother sister,man woman,day night,red blue,car truck,bird fish,apple banana,hand foot,hot cold,happy sad,run walk,big small,left right,black white,sun moon"
    ranks = {}
    for pair in pairs.split(","):
        a, b = pair.split()
        if a in index and b in index:
            scores = reader.geometry @ reader.geometry[index[a]]
            scores[index[a]] = -np.inf
            ranks[pair] = int(1 + (scores > scores[index[b]]).sum())
    results["pair_ranks"] = ranks
    return results


if __name__ == "__main__":
    from corpus import load_counts

    counts = load_counts()
    results = evaluate(counts, compile_model(counts))
    report = json.dumps(results, indent=2)
    print(report)
    (HERE / "results.json").write_text(report + "\n")
