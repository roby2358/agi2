# ex107j · A third word neither passage says

## Hypothesis before measurement

The call and response may evoke a common missing word. I expect support from two-step paths through content words absent from both passages to discriminate real answers from unrelated ones and from alternatives matched for lexical overlap. Comparing with all paths tests how much depends on observed words doing double duty.

## Plan

For each content word in the call collect its likely content successors one to eight positions away in construction text. For each content word in the answer collect its likely predecessors under the same relation. Weight each directed edge by count-shrunk positive PMI, excluding self links. Sum profiles over content occurrences in each passage.

The primary score is the cosine of successor and predecessor profiles after masking every word in either passage. Compare with all paths, reversed paths, and mean direct weight. No profile yields score zero. Pooling throws away order within passages, so shuffled text should tie. A high score can reflect common vocabulary even where no single interpretation bridges the text.

### Diagnostic added after observing the initial results

A repeated endpoint, for instance “bird” in both passages, may activate similar intermediates. Remove all endpoint tokens shared by the call and answer, still prohibiting any observed word as an intermediary. This disjoint-endpoint score forces copied answers to zero, so copy performance is uninformative for this diagnostic.

## Results

Use 89,685 construction windows. The weights use positive log observed/expected counts among content pairs, multiplied by c/(c+5). The table reports real-answer wins as percentages with half credit for ties. The first five controls share 6,612 calls. Same first uses 6,042 cases with another story's answer beginning on the same known word.

| Evidence | Random | Matched | Shuffle | Later | Copy | Same first |
|---|---:|---:|---:|---:|---:|---:|
| Hidden intermediary | 89.84 | 61.75 | 50.00 | 63.69 | 18.36 | 86.74 |
| All intermediaries | 90.00 | 62.95 | 50.00 | 64.10 | 18.80 | 86.92 |
| Hidden, arrow reversed | 87.27 | 55.75 | 50.00 | 59.69 | 16.68 | 84.57 |
| Direct pair mean | 86.27 | 67.94 | 50.00 | 66.36 | 44.99 | 82.11 |
| Hidden, disjoint endpoints | 48.66 | 61.58 | 50.00 | 53.73 | 98.81 | 45.75 |

**Hiding intermediaries leaves most of the score intact. Hiding shared endpoints changes the picture.** Every selected true answer shares a content word with its call. When a word occurs on both sides it can activate overlapping profiles even when the intermediary must be absent. Removing shared endpoints reduces evidence on the genuine side more often than on random alternatives. It also makes profiles shorter and sparser. Against controls matched on distinct content overlap, the score barely changes (61.75% to 61.58%). These are promising associations, although direct pairs still score higher there. In the disjoint control, a copied answer loses all its endpoints by design.

In the first saved example the road warning is followed by “is dangerous” or “is too modest”. Hidden-path cosine gives the genuine answer 0.541 and the alternative 0.441. In the next example, a later passage mentioning the big fish scores higher than the correct return to the drawing (0.692 versus 0.660). A shared imaginative neighborhood alone cannot settle timing.

All permutations tie. A path is computed from two population-level co-occurrences. The intermediate word may never have connected these endpoints in a single observed story. We cannot infer a particular missing event.

From the parent directory run `just cc-bank` once and `just cc-study ex107j`. [Results and examples](results.json) · [Poem](POEM.md)
