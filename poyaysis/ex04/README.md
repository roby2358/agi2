# ex04 — Looped CCG Transformer + FFN Associative DB + Compiled MDL Markov

Analytically compiled PyTorch transformer combining:
- **Looped CCG parser** (`ccg_transformer.py`, `lexicon.ccg`): Forward/Backward Application & Forward Composition over frozen `tokenizer.json` BPE tokens (active/passive, negation, modifiers, relative clauses, NP coordination, 3-way wh-questions).
- **FFN associative database** (`assoc_db.py`): 12-bit bipolar key-value slots (`W_down @ ReLU(W_up @ x + b)`) for open `(term0, relation, term1)` triples and transitive multi-hop queries.
- **Compiled MDL Markov chain** (`markov.py`): 316k variable-order *Moby-Dick* transitions stored in `ccg_weights.pt` for verbalization and out-of-grammar fallback.
- **Semantic embedding bank** (`semantic_emb.py`): 4,096×64 *Moby-Dick* PPMI+SVD vectors stored in `ccg_weights.pt` for cosine-similarity query fallback and Markov backoff.

## Usage

From `poyaysis/`:

```bash
# 1. Compile lexicon.ccg + Moby-Dick Markov + PPMI+SVD embeddings -> ex04/ccg_weights.pt
just compile-ccg
# or: uv run python ex04/compile_ccg.py

# 2. Interactive REPL (loads ex04/ccg_weights.pt without recompiling)
just chat-ccg
# or: uv run python ex04/chat_ccg.py

# One-shot CLI query
uv run python ex04/chat_ccg.py "Starbuck, who reports to Ahab, knows Ishmael. Who reports to Ahab?"

# 3. Isolated two-process experiment (21 probes x original/blank/edited)
just cc-ccg
# or: uv run python ex04/experiment.py

# 4. Unit & integration tests
uv run python -m unittest discover -s ex04/tests -v
```

## REPL Commands

- `:sample` — prefill the prompt with a sample passage (relative clauses, coordination, negation)
- `:db` — list stored `(term0, relation, term1)` triples
- `:neighbors <word>` — show nearest *Moby-Dick* semantic neighbors
- `:sim <w1> <w2>` — cosine similarity between two tokens
- `:spec` — print model, FFN DB, Markov, and semantic bank specs
- `:vocab` — list declared `lexicon.ccg` entries
- `:reset` — clear runtime FFN DB slots
- `:quit` — exit
