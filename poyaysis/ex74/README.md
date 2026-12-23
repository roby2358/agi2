# Ex74 · Three ways to count circles by color

## Explore the saved results

From `poyaysis/ex74`, launch the interactive notebook with [uv](https://docs.astral.sh/uv/).

```sh
just edit  # Open the notebook editor
just run   # Launch the interactive dashboard
just html  # Create or replace explore.html
```

The HTML snapshot shows the default views. Use `just run` to change the controls. The sandbox installs the dependencies listed in `explore.py`. No GPU or benchmark build is required. Switch metrics, choose a comparison baseline, or select several implementations to inspect individual trials.

The notebook uses `results.json` and loads `cuda-results.json` when the main report lacks CUDA timings. It checks the workload and model source hashes before combining reports. Run `just cc-cuda` on the host after changing ex72/model.py. Older CUDA samples remain excluded until then. Restart after regenerating the data.

## Run just the GPU measurement

From poyaysis/ex74 on the CUDA host, run

```sh
just cc-cuda
```

This uses ../../.venv/bin/python. If the host uses a different Python environment, activate it and run `python3 benchmark.py --cuda-only`. Use Python 3.12 and a CUDA-enabled PyTorch build. The GPU path has no dependency on Haskell, GCC, or the CPU binaries. The experiment uses the sibling ex72 source and results. It regenerates the input manifest in memory if the cache is absent and verifies its SHA-256.

The command writes **cuda-results.json** after confirming each row and total. It leaves the CPU report intact. Look for 10,964 records, 172 batches, and totals [1830, 1792]. Compare workload.ndjson_sha256 against results.json. The tensor_cuda entry includes incoming bytes through returned totals. Its resident entry times already-framed GPU inputs through device totals. They answer different performance questions.

## Reproduce all available backends

Use Linux x86-64, Git, Just, GCC, Python with the dependencies in requirements.txt, GHC 10.0.0.20261210 (10.0.1 RC1) and Cabal 3.16.1.0. With ghc and cabal on PATH and the Hackage index initialized by cabal update, run

```sh
just cc-run
```

The full run fetches the pinned Talos source, builds the SIMD executable and both packed libraries, runs tests, and writes results.json. It includes CUDA when available. Use `just cc-benchmark` to rerun with existing native binaries. Build artifacts and generated input stay under ignored cache/ and dist-newstyle/.

## Play with the Boolean implementation

```sh
just cc-packed
cat example.txt | ./repl.py
```

Or run `./repl.py` interactively. Enter one valid JSON object per line and a blank line to count. The packed program assumes the [ex72 grammar](../ex72/NOTES.md). It has no JSON validator. Use /help for commands.

See [NOTES.md](NOTES.md) for the measurements and limits. The previously scheduled generation experiment moved to [exN](../exN/NOTES.md).
