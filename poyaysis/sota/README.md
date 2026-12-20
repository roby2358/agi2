# SOTA on one GPU

## Generate text

From the repository root, run `cd poyaysis/sota` and then `just chat`
or `./repl.py`. Try `./repl.py < example.txt` for a scripted session.

```text
> Once upon a time
> /model moby
> /length 100
> /penalty 4
> The great white whale
> /model little
> /length 24
> The little girl
> /quit
```

Each prompt starts fresh. The REPL runs model D on CPU, starting with
TinyStories, 24 new BPE tokens and a 4× repetition penalty. Settings
persist across prompts and model switches. Use `/penalty 1` for raw
greedy output. Type `/help` for current settings. The report commands
`/scores`, `/samples` and `/registry` show saved runs across both corpora.

TinyStories uses the checked-in ex60 weights. Moby-Dick uses the local
`cuda_moby.npz` if available, then `cpu_moby.npz`. These archives are
gitignored. To build one from this folder without a GPU, run
`../../.venv/bin/python run.py moby --cpu-check` with the local novel.

## Rebuild and verify

Run from the repository root with the project's PyTorch environment.

```sh
.venv/bin/python poyaysis/sota/run.py
.venv/bin/python poyaysis/sota/run.py moby
python3 poyaysis/sota/verify.py cuda.json cuda_moby.json
python3 poyaysis/sota/repl.py
```

The default (`little`) runs the [ex64 experiment](NOTES.md) on 5,000
TinyStories with its original held-out evaluation. Append `--cpu-check`
to either training command for a single CPU pass.

`moby` uses the full local `samples/moby_dick_pg2701.txt` from the extracts
through the epilogue. It keeps the ex59 tokenizer, embeddings and attention
heads fixed. It samples four discovery windows in each of 500 equal regions,
calibrates D on all residuals and fits readouts A, B and D on every next-token
pair. Batches preserve the previous 15 tokens across boundaries. There is
no held-out score. The three sample continuations use the fitted D readout.

The CUDA run writes `cuda_moby.json` and local `cuda_moby.npz` in this folder.
The archive contains D's feed-forward weights and bias (`w`, `b`) and the
three readout matrices. CPU runs use the prefix `cpu`. The report verifier
checks counts for the local edition and consistency across runs. Timings
exclude tokenization, initial model loading and saving the weights.

Run `.venv/bin/python poyaysis/sota/test_continuous.py` to check batch boundaries.
The previous implementation is in [sota01](../sota01/README.md).
