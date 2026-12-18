# Ex50 · What should the REPL ask?

Run from poyaysis with the workspace venv.

```sh
OPENBLAS_NUM_THREADS=1 ../.venv/bin/python ex50/trial.py
OMP_NUM_THREADS=1 ../.venv/bin/python ex50/oracle.py
```

## Role comparisons

Give a rover one observed duty, guarding. Generate 40 live worlds using seed 50. Each has six candidates who guard and each gets a distinct pair of extra duties from six possibilities. Run SOTA's actual role search and check that all six share first place. Treat each tied candidate in turn as the intended answer. Ask whether it belongs to the group with a particular recorded feature. Recompute after each truthful answer.

| Policy | Identified /240 | Questions | Mean per case |
|---|---:|---:|---:|
| Source features alone |0|0|0|
| First alphabetical separating feature |240|678|2.825|
| Highest information gain |240|642|2.675|

The first row has nothing to ask because everyone guards. This isolates the feature inventory, not the older REPL's open request to teach more. Ex49's entropy under equal weights favors the most balanced binary split, the same preference as the old heuristic on identical options. The useful change is including destination features and following up on the remaining tie. Two candidates with identical evidence admit no split. A reply narrows a user's intended choice. It never turns an absent record into a denial or updates the underlying score.

## A grammatical question in familiar words

For “king helps pilot who calls queen and guards princess”, the final subject can be king or pilot. Reuse ex46's grounded clause reader and explicitly allow coordination at either of the two preceding levels. For a passive ending, the disputed participant becomes the patient. Across 120 permutations of four distinct names from five, both active and passive endings returned exactly the two expected graphs (240/240). A question about the differing field distinguishes them. This is a supplied attachment alternative for one pattern. No evidence in the sentence establishes which reading the speaker intended.

## Compiled categories

Load ex48's heads and matching rules. Read a restricted active fragment of the ex04 lexicon and assume single-word endpoint names. The heads route category subtrees. Symbolic matching selects the rule, and Python functions implement its semantic interpretation with identity for “to”. Compare six ordered name pairs across knows, follow, command, help, answer and reports to. All 36 triples agreed with ex04. Only the oracle check needs PyTorch. The full ex04 parser also handles many features outside this fragment.

The experiments separate three sources of answers. A user picks an intended reading, a recorded fact supplies evidence, and a simulated teacher in ex49 defines an experimental language. Keep those sources distinct in the REPL.
