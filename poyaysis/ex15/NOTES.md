# ex15 — A conversation built from analogies

The machine learned a spaceship from three sentences and answered **officer**. When the captain and officer exchanged duties, it answered **captain**. The more interesting result came from a different world. The machine could identify a steward while still being unable to tell what the steward administered.

## Try it

From the repository root run `sh poyaysis/ex15/run.sh --chat`. Use the repository Python environment with torch, tokenizers and NumPy. The launcher uses uv to supply SciPy if needed. The text before the vertical bar names the world in which to store the assertions. Questions need no prefix.

```text
What is a governor?
Who would that be in a corporation?
And in a hospital?
What do they all have in common?
Does a governor issue medical protocols?
spaceship | A captain commands a spaceship. An officer administers a section. A section belongs to a spaceship.
Who on the spaceship is like a governor?
Why?
```

The last two replies were

> An officer.
>
> An officer administers a section which belongs to a spaceship as a governor administers a province which belongs to a kingdom. I have no evidence that a captain administers anything.

In [the live trace](results/traces.json), turn 1 supplies the governor's two edges. Turn 10 supplies the officer's. Turn 11 fits and compiles the map. In target order captain, officer, section, spaceship, padding, the direct answer vector was approximately `[0, 0.999945, 0, 0, 0]`. Turn 12 retrieves the paired edges and their original sentences. No gradient update occurs.

## Procedure

1. Ran ex04's unittest suite first. All 25 tests passed. Checked the six smallest kingdom and corporation triples by hand, ran the solver on those triples, then repeated from English. All four combinations of anchor and verb settings gave identical records between the two inputs.
2. [language.py](language.py) recognizes a controlled verb phrase and splits off its noun phrases. Each clause uses two reversible single-token noun aliases and a distinct ex04 predicate for each verb. An initial attempt using inflected aliases failed on “answers”. Using the existing active entries solved it. Ex04's looped CCG parser binds the arguments and handles negation after this preprocessing. Each world has a separate associative memory and evidence log. Denials stay outside the positive graph. Question forms use explicit patterns. There is no Markov generation or embedding fallback.
3. Loaded four fictional worlds from [cases.py](cases.py). The controller starts each dialogue afresh. Only the evaluation harness uses the role table for an oracle or scoring. The ship has no runtime facts, map or compiled weights until introduced. The grammar and search rules are shared across worlds. These are authored tests based on the plan, including the published target transcript. They measure behavior on controlled fixtures, with no independent blind test of linguistic generalization.
4. [align.py](align.py) enumerates partial one-to-one node and verb assignments, maximizing the number of matched directed edges. It retains every optimum. The main condition allows identity and two supplied verb families covering leadership and administration. The blind condition removes that compatibility check during discovery. The organization pair is the sole anchor. No tested role pair is an anchor.
5. For a unique role, construct one adjacency operator per matched verb and its transpose on the matched subgraphs. Zero-pad unequal dimensions. Ex08 minimizes anchor error plus squared commutation error and a ridge penalty of 1e-5. If several optima agree on the role, fit the first and restrict explanations and shared evidence to their intersection. Disagreement on the role prompts clarification. The residual measures only selected edges. Excluded peculiarities such as a director inspecting a ward never enter that score.
6. Ex14 compiles F into width-two heads for each resolved query. Address zero carries the source role and address one the next source in sorted order. Decode only real target coordinates. Compare hard routing, soft routing at margin 20 and direct multiplication. [dialogue.py](dialogue.py) tracks the original topic, target comparisons and last explanation. It intersects matched source edges across comparisons, follows paths of up to two steps and renders the surviving predicate sequences. The English wording for a subdivision is supplied.
7. Scored semantic replies against the scripted dialogues. Checked cited pairs against the accepted correspondence, original turns and associative stores. Verified that questions left fact counts unchanged. [audit.py](audit.py) independently checked the serialized triples, polarity, operations and resolved arguments. Repeating the run reproduced all three JSON files byte for byte.

## Results

Run `sh poyaysis/ex15/run.sh` to regenerate [discovery](results/discovery.json), [scores and failures](results/scores.json) and [turn traces, fitted matrices and compiler manifests](results/traces.json). Run `python3 poyaysis/ex15/audit.py` to check the saved language records alone.

| Condition | Correct question turns / 34 | Complete dialogues / 9 |
|---|---:|---:|
| Compiled hard routing | 34 | 9 |
| Compiled soft routing | 34 | 9 |
| Direct F | 34 | 9 |
| Oracle F after ambiguity check | 34 | 9 |
| No verb dictionary in search | 31 | 8 |
| Fact lookup alone | 8 | 1 |
| Wrong address | 9 | 1 |
| Cyclically permuted output rows | 9 | 1 |
| Clear context before every question | 21 | 2 |

Teaching turns are excluded. The 34 questions include repeated probes. The 17 compiled lookups cover eight distinct source-world, role and target-world combinations, some under changed facts. Three paraphrases of governor to corporation all returned manager. The unresolved twins query stopped before compilation. All 30 distinct factual clauses and 34 question records passed the language audit. Three explanations cited seven matched edge pairs, all verified.

Maximum vector error against direct F was 5.44e-16 for hard routing and 4.61e-9 for soft routing. Minimum source mass was 1 and 0.99999999588 respectively. All 17 top answers agreed. The largest commutation residual was 2.74e-5. Wrong-address routing gave zero mass to the requested source. Controls can still answer independent questions, and a failed mapping can spoil later follow-ups.

## Where the analogy stops

**Anchor versus structure.** In the six-sentence trial even unrestricted search with zero anchors found one maximum correspondence. It recovered rules → runs, administers → oversees and belongs to → belongs to. With no anchor, the regularized linear solver returned the zero matrix. That matrix commutes perfectly and gives no answer. One organization pair sufficed to recover manager. The discrete search already identifies the roles. Attention executes the selected transformation. These results establish neither a need for attention nor spontaneous discovery by a trained transformer.

**Ambiguity.** An officer and a cadet both administered the section. Two optimal maps survived. Adding “An officer issues an order” matched the governor issuing a decree and resolved the tie. The explanation cited that extra pair. The duty swap and renamed, reordered haven also passed.

**A role can survive a broken analogy.** In the gap trial both administrators also inspect their whole organization. This keeps them connected to the anchor when the bay's membership edge is absent. With verb guidance the shared description weakened to “Each administers something.” The machine proposed that a bay belongs to a haven, citing the province. Asking twice produced the same tentative answer. Only after explicit teaching did the stronger subdivision description return.

Without verb guidance three equally good matches identified the steward. One mapped province to bay. Two mapped decree to bay instead. Only inspection survived as a shared outgoing duty. The machine withheld the membership proposal both times. Those three scored misses represent one underlying ambiguity. The prescribed answer was more specific than the remaining evidence warranted.

**Unknown versus denied.** Medical protocols were attested only for the chief physician. The governor question returned unknown until a human explicitly denied it. The manager analogy held on both sides of the denial.

## Limits

The user supplies a world namespace. The grammar handles a small inventory of verbs and question forms, generic roles and short paths. The search is exhaustive and intended for tiny graphs. Hypotheses reuse a verb unchanged when its counterpart is absent. We did not test contradictory assertions, learn the grammar or train a model. The linguistic analogy questions at the end of [the plan](EXPERIMENT.md) remain open.
