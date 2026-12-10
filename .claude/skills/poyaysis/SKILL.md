---
name: poyaysis
description: Rebuild the shared tokenizer for the Poyaysis experiment.
---

From the root or `poyaysis/`, run `just train-tokenizer` with the project's Python environment active.
Pass a vocabulary size such as `just train-tokenizer 2048` to change the target.
The recipe fits both corpora once and writes `poyaysis/tokenizer.json`.

The reporting rows in `training.txt` use the Pequod's whaleboat assignments
from chapters 26–27 of `samples/moby_dick_pg2701.txt`. Starbuck, Stubb, and
Flask answer to Ahab; their harpooneers are Queequeg, Tashtego, and Daggoo,
respectively. The learned reader samples its training episodes from these
same facts. Synthetic switch controls can assign different managers to test
whether answers follow the supplied text.

Run `just cc-lookup` from either directory to score `poyaysis/eval.txt`.
Each row describes its own complete reporting forest, with queries limited to
two hops. Missing names return `unknown` for identity queries. Membership
questions use closed-world yes/no answers. The scorer reloads temporary NumPy
artifacts for both linear attention and its compiled weight matrix and checks
each intermediate hop against a dictionary lookup. Fuzzy rows use a separate
arithmetic reference.

The same exam scores the fixed-weight transformer parser on the reporting
rows. It takes word and punctuation tokens, binds names with positional heads
and ReLU template detectors, and sends the resulting fact matrix and subject
vector to the compiled two-hop lookup. Run `just cc-test-parser` in
`poyaysis/` for corpus coverage and malformed-input tests.

Run `just cc-transfer` from either directory to induce a shortest sequence of
forward/backward relation reads from the labeled numerical and chronological
chains. The second process reads only the saved operation, constructs fresh
reporting forests, and scores the same questions with and without the operation.
The parser supplies the meaning of each question form and the direct edge lookup.

Run `just cc-transformer` to compile the saved operation into a standalone
PyTorch reporting transformer and score the same 864 membership questions
with the operation enabled and disabled. Input is word/punctuation IDs in a
64-entry local vocabulary. The transformer builds fact slots from tokens and
returns no/yes scores. A single linear-attention head reads the same fact
slots on each iteration, using the previous query state as input. The saved
direction sequence controls the orientation and number of reads.

Run `just cc-acquire-facts` to test activation-derived fact memory. A reader
process receives facts, encodes them with the frozen BPE vocabulary, and saves
only compiled weight tensors. After it exits, a question-only process tests
original, empty, and edited memories. The harness checks individual answers.

Run `just cc-context-weights` for the learned transformer variant. It trains
a tied self-attention block on synthetic two-fact episodes, freezes the base,
and compiles reader activations into a query-side feed-forward projection.
A fresh process receives only base weights, deltas, and BPE questions.

Run `just cc-compiled-base` to repeat that experiment with deterministic
base weights derived from the reporting template and vocabulary. This
variant uses the same model class and folding test with zero optimizer steps.
