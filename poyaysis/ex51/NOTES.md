# ex51 — When an object becomes the next subject

On 1,000 TinyStories, 27 independent stories shared this correspondence across a sentence boundary.

    X sees Y. Y is Z.
    2024   he → cave → open
    2044   bob → fish → sad
    2074   sue → staff → amazing

The map sends cave to fish in **both** positions. The search received no list of narrative patterns. It did receive grammar, order, and exact verb lemmas. The handoff view in results.json is a post hoc illustration drawn from all frequent pairs.

## Procedure

Use samples/data00.json (SHA256 f70e719a1dc8c4a0108cf88007abaff4665716d5191759a6c93200ba71b10074). From poyaysis, run the following once for the whole series. For this experiment alone use 3000 instead of 100000. Remove samples/events51 before changing the input or parser.

    uv venv --python 3.11 /tmp/stories
    uv pip install --python /tmp/stories/bin/python spacy==3.8.7 click==8.1.8 typer==0.16.0 https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/stories/bin/python ex51/parse.py 14 100000
    python3 ex51/run.py

The frozen parser supplies ordered subject, signed predicate and optional object or complement triples. Cache sentence lists, story IDs and hashes locally. Reserve rows 0–499 for development and 500–1999 for a later test. Fit on 2000–2999. Drop byte-identical stories by text hash, giving reserved rows precedence. No summaries or prompt labels enter the search.

For adjacent extracted events, replace endpoint strings by numbers in first appearance order. Zero denotes absence. Keep a sentence-change bit. Equal keys give an exact correspondence on this small subgraph, partial with respect to the story. Require five distinct training stories. Evaluate all fits on the same untouched development stories.

| Training condition | Frequent pairs | Matched windows / 10,182 | Stories / 500 |
|---|---:|---:|---:|
| Original |571|3367|496|
| Shuffle sentences within story |525|3064|494|
| Redistribute sentences preserving story sentence counts |549|3042|493|
| Permute subjects and filled objects separately |576|3226|494|

The last shuffle preserves global endpoint role counts, verbs and object occupancy. Each control uses seed 51. Original order helps a little. Mere recurrence is weak evidence since rewiring yields even more frequent pair types. Surface identity conflates different speakers' “I” and misses noun–pronoun links. Extracted neighbors may skip entire clauses. These are grammatical correspondences. A causal interpretation would require further evidence.
