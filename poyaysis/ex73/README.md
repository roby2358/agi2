# Ex73 · Two queries from one encoder evaluation

From this directory use the repository's Python 3.12 virtual environment with the packages pinned in requirements.txt. To regenerate the complete experiment run

```sh
just cc-run
```

The recipe checks for the ex72 cache, runs ex72 if its artifacts are absent, runs the unit tests and starts five isolated CPU workers in sequence. The baseline must match the ex72 manifest, state and output hashes before the extension workers run. If an existing reference differs, investigate the mismatch before regenerating it.

Each variant starts from the same saved ex72 model. The parallel version attaches Q2 to the existing features. The attention version reads the earlier field slots. The two reload workers reconstruct the corresponding architecture and load its full state dictionary from cache/ with strict key checking. They repeat the suite and compare against the original output bytes. See [results.json](results.json) for measurements and [NOTES.md](NOTES.md) for interpretation.

## Try it

```sh
just chat
```

The default mode answers both queries. An empty line or /run submits the batch. EOF also submits, so `cat example.txt | ./repl.py` works after preparation. Try this comparison in the REPL.

```text
/base
{"color":"red","shape":"circle"}
{"color":"blue","shape":"square"}
/run
/parallel
{"color":"red","shape":"circle"}
{"color":"blue","shape":"square"}
/run
/attention
{"color":"red","shape":"square","note":"circle"}
{"color":"blue","shape":"circle","tag":"red"}
/run
```

The first two batches give the same circle count by color. The second also gives one red circle. In the third, the red object is square and the circle is blue. The optional fields contain misleading words. Try /help for limits. The REPL assumes [valid ex72 inputs](../ex72/NOTES.md).

## Files

- extend.py loads the original state and builds the two extensions.
- run73.py runs each stage in a new interpreter. test/replay.py performs the measurements and calls the independent ex72 oracle.
- cache/ contains the regenerated weights, unrounded Q1 byte streams and individual worker reports. The combined results.json includes the original, added and reloaded tensor hashes.
- The REPL constructs the selected extension from the original frozen model. The replay workers additionally exercise serialized extension files.
