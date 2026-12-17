# ex11 — When does an analogy enable another analogy?

In all five clean worlds, the first round left roughly one fact in five undiscovered. With conservative rules the system recovered the rest over subsequent rounds. With permissive rules it continued adding false facts even after all true facts were present.

## Procedure

Run `sh poyaysis/run_analogies.sh` from the repository root. [experiment.py](experiment.py) uses [ex10's generator and fitting procedure](../ex10/NOTES.md) on the same seeds 0–4. Each condition starts from scratch with the same first round.

1. Learn rules from complete systems at minimum agreement .78 and support 24. Collect proposals for all incomplete systems simultaneously.
2. Add every accepted proposal permanently to its local fact set. In the next round an inferred slot can supply evidence for another rule. Track the original visible slots underpinning each inference by taking the union of its antecedents' histories.
3. Either keep the donor library fixed or recompute frequencies from donors plus the evolving targets. Compare agreement cutoffs .78 and .64 starting in round two. Re-estimation counts missing facts as absent, which can penalize valid rules before completion. The fixed-low control reapplies .64 to donors alone.
4. Refit the rank-10 embedding after each round, with all accumulated additions weighted .85. Record reconstruction mean squared error on initially unseen entries. Only the symbolic predictions feed back. This isolates chaining from any effect of embedding-based retrieval.
5. Stop at the first empty batch or round 16. Every run reached an empty batch by round nine. Since no fact can be retracted and the vocabulary is finite, eventual saturation is guaranteed. Correctness at saturation is the question.

## Measurements

[Per-round results](results.csv) give counts, mean agreement of winning rules for fresh facts, cumulative precision and recall, and reconstruction error. A blank agreement means no proposals. Averages below weight the five seeds equally.

| Fixed .78 | New facts | New facts with ≥3 original inputs | Cumulative recall | MSE |
|---|---:|---:|---:|---:|
| Round 1 | 3511.6 | 0 | .8161 | .04959 |
| Round 2 | 764.0 | 764.0 | .9939 | .01394 |
| Round 3 | 26.4 | 26.4 | 1 | .01343 |
| Round 4 | 0 | 0 | 1 | .01343 |

[One complete chain](chain.json) starts with six visible functions in biology/tissue/9. The learner recovers buffering in round one, repair in round two, and planning from buffering plus repair in round three. Each step lists generation, conclusion, antecedents, original inputs, donor agreement, support and correctness. The final antecedent differs from the generator's balance and coordination pair. Both pairs imply all six primitive cues here. Successful prediction alone cannot identify the generating mechanism.

| Library after round 1 | Cutoff | First empty round | Mean additions | Final precision | Final recall | MSE |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | .78 | 4 | 4302 | 1 | 1 | .01343 |
| Re-estimated | .78 | 5 | 4302 | 1 | 1 | .01343 |
| Fixed | .64 | 5–8 | 14291.2 | .3041 | 1 | .42520 |
| Re-estimated | .64 | 6–9 | 16159 | .2666 | 1 | .50419 |

The lower threshold alone produced extensive errors. Re-estimation made the final outcome worse. In round four, permissive re-estimation added an average of 2,319 facts, **all false**, with mean rule agreement .791. Agreement among examples contaminated with prior guesses is a poor confidence measure.

The multi-input histories demonstrate composition of known rules. We counted dependencies, without assigning new names or testing whether a learned higher-order concept transfers independently. The perfect conservative results rely on clean deterministic rules. [ex12](../ex12/NOTES.md) introduces counterexamples.
