"""Scale ex54 without changing any predictor or the test split."""

from pathlib import Path
import sys, json, gzip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ex54.predict import fit, evaluate, transform, split

here = Path(__file__).resolve().parent
artifact = here / "continuations.json.gz"


def compile_size(size):
    train, _, test = split(size)
    rows = transform(train)
    del train
    model = fit(rows)
    print("fit", size, len(model["table"]), flush=True)
    if size == 98000:
        with gzip.GzipFile(
            filename=str(artifact), mode="wb", mtime=0, compresslevel=5
        ) as out:
            out.write(json.dumps(model, sort_keys=True, separators=(",", ":")).encode())
        del model
        model = json.loads(gzip.decompress(artifact.read_bytes()))
    r = evaluate(model, transform(test))
    r["train"] = len(rows)
    r["events"] = sum(map(len, rows.values()))
    r["verbs"] = len(model["freq"])
    for example in r["examples"].values():
        _, i, j = example["count_story_index"]
        example["witness"] = rows[i][j - int(example["context"][1]) : j + 1]
    print(size, r["scores"], flush=True)
    (here / f"results{size}.json").write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    compile_size(int(sys.argv[1]))
