# Ex72 · A compiled query over JSON bytes

From this directory, with Python 3.12 and the packages in requirements.txt installed in the repository's .venv, reproduce the full experiment with

```sh
just cc-run
```

This runs the tests, regenerates the models and replay inputs under ignored cache/, starts a fresh Python interpreter and writes results.json. No corpus, GPU or training step is needed. Use just cc-test for the unit tests alone.

Try the default query with `cat example.txt | ./repl.py` or start `./repl.py` and enter

```text
{"color":"red","shape":"square","note":"circle"}
{"shape":"circle","color":"blue"}
/run
/query shape color red
{"color":"red","shape":"square","note":"circle"}
/run
```

Expect blue 1 in the first batch and square 1 in the second. Each /query replaces the standalone model. Use /help for the input limits. Supply valid records under the [contract](NOTES.md). There is no JSON validator in the inference path.

## Replay in ex73

Keep cache/float64.pt and cache/float32.pt with cache/saved.json and cache/batches.json. The .pt files contain the entire Q1 state dictionary. Construct the architecture with compile_query(Q1, dtype) from model.py and load with strict=True. Index 0 is the encoder and index 1 is the query. The encoder's ordinals method exposes the four slots.

For each family and batch in file order, join the ASCII lines with LF, call frame, and run Q1. Update a single SHA-256 stream per precision with the contiguous raw bytes of the unrounded row matrix followed by those of the unrounded column totals for each batch, in native little-endian order. Compare with queries[0].output_sha256 for that precision in [results.json](results.json). The report also records the input manifest hash, archive hashes, named tensor hashes and shapes. Preserve the original reference report before rerunning if comparing environments. Serialization and timings can depend on the environment.
