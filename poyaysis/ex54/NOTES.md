# ex54 — Which verb comes next?

Run `python3 ex54/predict.py` and `python3 ex54/choices.py` from poyaysis. Use the same 1,000 stories and the 1,500 reserved test stories. These are exploratory probes. We added the second after seeing the first.

For each observed context with a successor in at least five training stories, compile continuation counts and one source location per verb. Start with global successor frequencies. For each matching context in increasing length, add ten pseudo-observations distributed according to the previous scores, then normalize. Break ties alphabetically. No tuning. All predictors see only extracted prefix events, though the parser processed complete sentences.

* **Open** hides the predicate at floor(0.75 × event count). Score exact signed lemma, once per story.
* **Choice** takes the first four distinct predicates from the midpoint onward, alphabetizes them and asks which appeared first. Require three prior events and four options. Unseen candidates score zero. These distractors come from the very same story. This is a test of local order with candidate information, considerably narrower than ranking possible endings.

| Context | Open first / 1500 | Open top three | Choice first / 1495 |
|---|---:|---:|---:|
| Frequency |319|426|419|
| Last literal subject and object |318|447|440|
| Last verb |312|438|449|
| Last one through three verbs |305|436|452|
| One ex51 event |317|444|461|
| Through two |314|442|462|
| Through three |313|440|463|
| Variable verbs through three |313|417|427|
| Verb, variable and fixed at each length |311|418|435|

The recursive column uses the flat equivalents of the joined motifs verified in ex52. All models use the five-story threshold without ex53's storage filter. Only 12 open prompts reached depth three. It changed five pair predictions, losing one correct answer and gaining none. Where the lexical context fired and disagreed with recursion, recursion was right 18 times and the lexical guess 15 times out of 166.

In story 795 the frog is happy, “you” are kind and Lily plays. The model ranks play above say, find and go. Play is correct. The longest context has just one witness for that continuation (story 2013, event 12). Repetition can solve it.

On choice, shuffling order or story membership reduces 463 to 436 or 433. Permuting endpoints preserves verb order and gets 465. Most of the gain over frequency is already present with one event. We cannot attribute this to recurring character roles or plot understanding.
