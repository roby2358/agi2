---
name: poyaysis
description: Rebuild the shared tokenizer for the Poyaysis experiment.
---

From the root or `poyaysis/`, run `just train-tokenizer` with the project's Python environment active.
Pass a vocabulary size such as `just train-tokenizer 2048` to change the target.
The recipe fits both corpora once and writes `poyaysis/tokenizer.json`.

Run `just cc-lookup` from either directory to score `poyaysis/eval.txt`.
Each row describes its own complete reporting forest, with queries limited to
two hops. Missing names return `unknown` for identity queries. Membership
questions use closed-world yes/no answers. The scorer reloads temporary NumPy
artifacts for both linear attention and its compiled weight matrix and checks
each intermediate hop against a dictionary lookup. Fuzzy rows use a separate
arithmetic reference.
