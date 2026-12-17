# ex09 — Can one graph find its own gaps?

A permutation swapping two regions preserved every internal fact in the clean world. Giving each region a unique external connection broke the global symmetry while leaving the local swap exact. With damage, identifying a missing role proved easier than predicting a missing relationship.

## Run and inputs

From the repository root run `sh poyaysis/run_analogies.sh` with uv. This runs ex09 through ex12 and [five checks](../verify_analogies.py) on CPU with Python 3.12 and pinned dependencies. Outputs are overwritten. The [experiment](experiment.py) writes [results.csv](results.csv). All measurements below use seeds 0–49 and seven comparisons per seed per condition.

1. Construct eight regions with eight vertices and 13 directed edges each. The same 11 relation labels recur. Independently shuffle vertex IDs within regions. The learner gets region boundaries and shared verbs. It never gets cross-region vertex pairs or role numbers.
2. In damage trials remove one of five peripheral vertices from each of four regions, then independently drop 15% of their remaining edges. Rewire each surviving destination in **all** regions with the listed probability, sampling uniformly within its region. A draw can leave a fact unchanged. Hold out clean facts on surviving vertices for edge scoring. Score deleted vertices separately.
3. Select the region with most observed internal facts, breaking ties by size then order. Represent each vertex by normalized incoming and outgoing verb counts. Maximize summed cosine similarity by linear assignment with dummy matches worth 0.44. Each reference vertex and its matches form a proposed role class. A dummy signals a possible missing instance. Transport reference facts between matched endpoints and flag unobserved ones.
4. Swap each matched pair and fix all other vertices. For binary relation adjacency matrices T and swap permutation P, the squared Frobenius norm of PT − TP equals the size of the symmetric difference between original and permuted edges. Sum across verbs and divide by total facts. Separately compare transported and observed internal facts on matched vertices, normalizing by transported count. The latter excludes unmatched vertices, so read it alongside role recall. The assignment optimizes an incidence proxy. We check commutation afterward.

## Observations

| Condition | Correct roles / surviving roles | Global error | Local error | Node precision / recall | Edge precision / recall |
|---|---:|---:|---:|---:|---:|
| Clean | 100% | 0 | 0 | — | — |
| Unique external verbs | 100% | .0357 | 0 | — | — |
| External + damage | 98.88% | .0868 | .0796 | .883 / .980 | .950 / .847 |
| Also 5% rewiring | 98.54% | .1252 | .2269 | .840 / .970 | .702 / .835 |
| Also 20% rewiring | 95.77% | .2224 | .6115 | .664 / .950 | .515 / .688 |

Errors are comparison means. Recovery metrics pool counts. Empty denominators are blank. Unique external verbs connect local index zero in each region to a common hub. They rule out exact whole-region swaps, although other symmetries could remain.

A reference can itself contain a bad edge. At 20% rewiring almost half the proposed edges were false even with high role recall. This motivates using multiple reference systems in [ex10](../ex10/NOTES.md). These graphs have distinctive typed neighborhoods and known boundaries. The experiment leaves segmentation and ambiguous repeated roles open. Its discrete swaps also differ from ex08's unconstrained embedding maps, so the noise scores are not directly comparable.
