"""Parse once. Cache one numbered row per story, including empty sentences."""

import gzip, json, hashlib, multiprocessing, sys
from pathlib import Path
import spacy

root = Path(__file__).resolve().parents[2]
source = root / "samples/data00.json"
cache = root / "samples/events51"
nlp = spacy.load("en_core_web_sm", disable=["ner"])


def events(sentence):
    for v in sentence:
        if v.pos_ not in {"VERB", "AUX"}:
            continue
        children = list(v.children)
        s = next((t for t in children if t.dep_ in ("nsubj", "nsubjpass")), None)
        if s is None:
            continue
        o = next((t for t in children if t.dep_ in ("dobj", "attr", "acomp")), None)
        verb = (
            "!" if any(t.dep_ == "neg" for t in children) else ""
        ) + v.lemma_.lower()
        yield [s.lower_, verb, o.lower_ if o is not None else ""]


def chunk(arg):
    start, rows = arg
    path = cache / f"{start}.gz"
    if path.exists():
        return
    with gzip.open(path.with_suffix(".tmp"), "wt") as out:
        for i, doc in enumerate(nlp.pipe(rows, batch_size=32), start):
            sentences = [list(events(sent)) for sent in doc.sents]
            out.write(
                json.dumps(
                    [i, hashlib.sha256(rows[i - start].encode()).hexdigest(), sentences]
                )
                + "\n"
            )
    path.with_suffix(".tmp").replace(path)
    print(start, flush=True)


if __name__ == "__main__":
    cache.mkdir(exist_ok=True)
    data = [x["story"] for x in json.loads(source.read_text())]
    with multiprocessing.get_context("fork").Pool(int(sys.argv[1])) as pool:
        pool.map(
            chunk,
            [(i, data[i : i + 1000]) for i in range(0, int(sys.argv[2]), 1000)],
            chunksize=1,
        )
