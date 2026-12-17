# ex10 — Can internal analogies supply training examples?

Run `sh poyaysis/run_analogies.sh` from the repository root. [experiment.py](experiment.py) runs both sizes. [world.py](world.py) contains the generator, rule learner and embedding fit shared with ex11 and ex12.

## A. Follow a single missing Treasurer

1. Three regions have a Governor, Treasury and Treasurer. The Treasurer advises the Governor and manages the Treasury. Two control regions have just one of Governor or Treasury. Hide the Treasurer and both incident facts in a sixth region.
2. Run ex09's incidence assignment on an anonymous complete region and the target. The two surviving entities exchange local indices. The reference Treasurer has no match. In [trace.json](trace.json) the root is 0 and verbs 0–4 denote Governor, Treasury, Treasurer, advises and manages respectively.
3. Count one- and two-slot antecedents among the five references. Each single cue predicts Treasurer in 3/4 cases. Together they predict all three missing facts in 3/3. Require at least two witnesses and 95% agreement. The three proposals exactly match the withheld set.
4. Fit a three-dimensional SVD basis to donor individuals' role and outgoing-edge indicators. Average the three matched Treasurer vectors and decode. In the trace's column order the result is [0, 1, 1, 1, 0]. This is a prototype from identical examples.
5. Fit a separate rank-two region embedding before and after assigning 0.85 to each proposed fact. The three hidden scores rise from 0 to 0.879 each. The observed scores move from 1 to 0.960. The plot uses fixed normalized sums in reconstructed fact coordinates to avoid comparing rotated latent axes. Reference dots show original observations and overlap.

![Target moves toward the three complete regions](small.png)

This demonstrates the mechanics. Three copies of a single pattern provide little evidence about generalization.

## B. Seven domains

Each seed generates 1,344 systems across biology, government, computing, economics, language, engineering and society. Each domain has 12 named systems with 16 variants apiece. Eight variants are complete references and eight are partial targets. Each local entity occupies a slot linked to its system by a verb. A second fact can connect two such entities. [Examples](examples.json) show the target with most proposals per domain for seed 0, including local renderings and answer keys.

- Draw six primitive functions independently. Two favored functions per domain occur with probability .78 and the rest with .57. Twelve planted two-input rules create further roles and links in three layers. For example, containment and signaling imply regulation, while signaling and sensing imply monitoring. Regulation and monitoring together imply auditing.
- Reveal primitive functions, 6–30% of derived slots in expectation depending on domain, and no derived links in targets. Keep the complete targets for scoring. Names are illustrative. The rules define synthetic truth even where their local renderings sound implausible.
- Supply a shared slot vocabulary at this scale. Count how often each fact follows a visible slot or pair in complete references. Keep rules with at least 24 witnesses to the antecedent and agreement of at least .78. Take the highest agreement per proposed fact, then highest support, then lexical order. Require both endpoints for a link. Each round reads only the previous state.
- Fit a rank-10 system-by-fact reconstruction by truncated SVD. Observed entries are 1, guesses .85 and other entries 0. This treats unobserved entries as weak evidence through the zero-filled target. Smoothing adds a graph Laplacian penalty on reconstructed rows. Each target connects uniformly to references containing all its primitive cues. Factor I + L by Cholesky, transform the data, truncate, then undo the transform. This encourages agreement across analogous contexts. We do not fit a continuous commutator regularizer here.

### Results

Mean pooled average precision over seeds 0–4 from [results.csv](results.csv). Rank every unobserved target entry, using stable row order for ties. Average precision is the mean precision at each true hit. The last column removes every proposal of the full rule set from **all** methods before ranking, including false proposals if any. It tests generalization beyond direct targets.

| Training or ranking method | All unseen | Outside proposals |
|---|---:|---:|
| Donor frequency | .2631 | .0392 |
| Ordinary SVD | .5651 | .0437 |
| Smoothed SVD | .5177 | .0737 |
| Single-cue proposals | .6974 | .0390 |
| Single and paired cues | .9479 | .2520 |
| Both cues plus smoothing | .9390 | .1652 |

Single cues recovered 24.39% of withheld facts. Allowing pairs recovered 81.61%, averaging 1,538.8 new entities and 1,972.8 links per seed with no false proposals. The raw proposal columns count additions before fitting. Methods without additions use zero placeholders there. Smoothing reduced the benefit of paired cues. Even outside the proposed set, the fitted scores improved substantially, though .252 leaves considerable uncertainty.

### Could the system assemble an unseen combination?

[composition.py](composition.py) holds out one entire domain at a time. Also remove every donor where regulation and buffering co-occur. Supply only primitive cues in test systems. Over 35 folds and 3,360 targets, all 538 true joint occurrences were predicted, with both links and no spurious joint occurrences ([counts](composition.csv)). This measures only the specified conjunction. Two separate learned rules suffice.

The generator makes these implications exact. Domain differences come from cue frequencies, disclosure and labels. The system created new local instances and combinations of known relations. It has yet to invent a primitive relation or infer this vocabulary from language. [ex11](../ex11/NOTES.md) tests whether new instances enable deeper inferences.
