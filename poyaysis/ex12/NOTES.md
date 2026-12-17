# ex12 — Where should an analogy stop?

A local exception rule rejected all 1,460 directly forbidden facts with observable context. It accepted all 642 directly forbidden facts whose exception had no explicit marker. The result separates two situations that look like gaps in a partial graph.

## Procedure

Run `sh poyaysis/run_analogies.sh` from the repository root. [experiment.py](experiment.py) uses [the shared generator](../ex10/world.py) with exceptions enabled. As in ex10, each seed contains 672 complete references and 672 incomplete targets. Use seeds 0–4. Test one round to isolate the boundary decision from later feedback.

Assign equal numbers of systems to four conditions by variant index. The learner receives no index or condition ID.

| Kind | Visible evidence | Change to synthetic truth |
|---|---|---|
| 0 | Ordinary cues | No change |
| 1 | Decentralized | Containment plus signaling no longer creates a regulator |
| 2 | Broadcast | Signaling plus sensing no longer creates a monitor |
| 3 | No dedicated marker | Storage plus exchange no longer creates a buffer |

When the triggering cues occur, suppress both the role and its incident link. Later rules requiring that role can also fail. The remaining cues create deliberately misleading matches to intact systems. Continue withholding real facts as usual. This mixes genuine gaps with legitimate absences.

Compare rules transferred from a clean world to rules estimated on exception-bearing references. Require 24 antecedent examples. For the contextual veto, start with the local .70 rules. For each proposed rule, examine each additional visible slot separately. Reject that rule if at least ten complete references share the antecedent and that slot and fewer than 25% contain the proposed fact. Another surviving rule may still propose the same fact. The check receives neither a list of marker names nor an answer key.

## Measurements

[Raw counts](results.csv) include all errors in precision. The last three columns below count only direct violations, so downstream errors can remain even when direct counts are zero. Precision pools proposals. Recall averages the 20 seed-by-condition recalls equally.

| Reference set and decision | Precision | Recall | Decentralized / 734 | Broadcast / 726 | Unmarked / 642 |
|---|---:|---:|---:|---:|---:|
| Clean transfer .78 | .8572 | .8416 | 734 | 726 | 642 |
| Local .78 | .9801 | .5867 | 174 | 4 | 0 |
| Local .90 | 1 | .5653 | 0 | 0 | 0 |
| Local .70 | .7498 | .8421 | 734 | 726 | 642 |
| Local .70 + veto | .8139 | .8421 | 0 | 0 | 642 |

The matched .70 comparison isolates the veto. It improved precision without losing measured recall. Clean transfer still achieved higher overall precision at similar recall, despite violating every direct exception. Aggregate scores alone conceal which kinds of error a method makes.

At .90 the learner avoided every violation by making fewer proposals. That does not establish that it recognized individual unmarked exceptions. When two systems have identical observable facts and different hidden answers, a rule using only those observations must give them the same prediction. External evidence or abstention is needed to resolve that ambiguity.

These boundaries were learned from complete counterexamples in a shared vocabulary. We did not test whether an embedding commutator alone could distinguish a legitimate absence from missing evidence, or whether a proposed role would be desirable in the real world.
