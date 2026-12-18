# ex13 — Did a small transformer learn the map?

**The models memorized every training translation and missed every clean held-out translation.** This happened even when one known pair and the two directed cycles were sufficient to recover every answer by following edges. No individual head met the proposed evidentiary standard. The experiment leaves open whether a transformer that actually generalizes would use an intertwiner.

## Record and reproduction

Run `sh poyaysis/ex13/run.sh` from the repository root. The script uses the repository's Python environment (override with PYTHON), Linux multiprocessing, PyTorch 2.5.1 on CPU and NumPy. It uses uv for the plotting environment. EX13_CACHE defaults to /tmp/ex13. This is scratch space for checkpoints, which can be regenerated. The durable record is in [results](results/). The script overwrites the generated files.

- [Plan](EXPERIMENT.md), [compiled control](control.py), [training](train.py), [probe mathematics](geometry.py), [head measurements and interventions](inspect_heads.py).
- [Per-run results](results/summary.csv), [checkpoint history](results/trajectory.csv), [width, routing and spectral comparisons](results/extra.csv), [output diagnostics](results/diagnostics.csv).
- Each main run has a JSON graph, pairing, split and learning history plus CSVs for heads, widths, groups, Fourier modes and intervention effects. For example, [A0](results/A0.json) is seed zero on the clean ring. Indices start at zero. In a history entry, step means accuracy on the step relation and update means optimizer step.

Training ran concurrently with control construction. We checked the control before interpreting trained heads. The first intervention implementation failed a shape check when substituting attention. We corrected the head summation, restored three interrupted run records from the six saved checkpoints each and completed the analysis. The reproduction script runs these stages sequentially.

## 1. Check whether we can detect a known map

The [ex14a control](results/control.json) uses two independent orthogonal bases for a 32-cycle. Compile the exact translation into one width-32 OV matrix or four width-eight SVD blocks, then route one of two payloads by hard attention. This tests the algebra and the probe without a trained residual stack.

| Measurement | One wide head | Four narrow heads |
|---|---:|---:|
| Mean individual residual in known coordinates | < 1e−14 | .6123 |
| Combined residual in known coordinates | < 1e−14 | < 1e−14 |
| Correct / swapped routing accuracy | 100% / 0% | 100% / 0% |
| Retrieval using 31 centered components | 100% | 100% |
| Retrieval using eight components | 37.5% | 37.5% |

Two warnings follow. Perfectly useful components can look bad in isolation. A bad route also leaves the OV equation intact while every prediction fails.

The centered orthogonal code has 31 equal nonzero singular values. Independent eight-dimensional PCA projections can keep different parts of it. As a check, embed just four sine/cosine pairs in independent 72-wide spaces. Their eight-dimensional span is closed under both operations. The same fitted probe recovers 100% of held-out edges and translations with residual below 1e−14. This establishes sensitivity to one special geometry.

## 2. Train matched small transformers

Use the [ex05 pre-normalized GPT](../ex05/trained_gpt.py) with four blocks, width 72, eight heads of width nine, feedforward width 144, no dropout and 72 token IDs. Each question has two payload positions, an operation and a selector pointing to the source position. The other payload is padding half the time and an independent random entity otherwise. Only the answer following the selector contributes cross-entropy. We varied selector position and distractors within one fixed template. An incidental training distractor can equal the answer by chance. No held-out translation is used as a supervised pair.

The 64 entities have opaque names, with separate ranges for X and Y. Sample step, reflection, identity and translation uniformly. Train both directions on 20 paired positions, reserve four for validation and eight for testing. All entities participate in within-world training. Each seed fixes the vocabulary, graph, anchors, initialization and sampling stream. Use AdamW at .0003, batch size 64 and 10,000 updates per model. Save six checkpoints. The main sweep used five seeds per condition.

| World | Broken directed correspondences | Training translation | Test without distractor | Test with distractor | Mean head residual ± seed SD |
|---|---:|---:|---:|---:|---:|
| A, clean ring | 0% | 100% | 0% | 0% | .728 ± .012 |
| B, three Y edges changed | 4.69% | 100% | 0% | 0% | .731 ± .014 |
| C, thirteen Y edges changed | 20.31% | 100% | 0% | .39% | .729 ± .012 |
| D, random bijection | 98.12% | 100% | 0% | 0% | .728 ± .012 |
| E, held-out regions | 12.5% | 100% | 0% | 0% | .742 ± .009 |

Table values use the final checkpoint and equal weight per seed. Test prompts repeat the 16 directional questions 16 times per condition. Templates share underlying facts. The within-world checks on those same entities all reached 100%. Those edges were seen during training. A direct algorithm following step from one known pair in A recovered all eight held-out pairs in every seed.

**Checkpoint selection failed as a measure of progress.** Maximizing validation translation accuracy and breaking ties by loss selected initialization 19 times and update 100 six times. Those selected models averaged 1.48% clean test accuracy in each ring condition and .47% in E. We kept their intervention records and additionally inspected the fixed final checkpoint. These are distinct analyses.

![Learning histories on the clean ring](results/trajectory.png)

In A, mean translation training accuracy reached 100% at update 500. Validation accuracy was zero from update 100 onward. Validation cross-entropy rose from 5.29 at update 500 to 8.49 at update 10,000. The average head residual fell from .784 to .700 by update 500 before rising to .728. Mean effective rank remained near 8.7 of nine. There was no observed transition to successful generalization. The fixed curve tracks layer zero, head zero. Candidate identity can change at each checkpoint.

## 3. Inspect the learned heads

Reconstruct the attention write including value and output biases. Assert agreement with PyTorch before the residual addition. Average over 12 calibration contexts per entity and use fresh contexts for retrieval. The source is the normalized input at the tagged entity. The target is the post-attention residual at the query of an independent identity prompt. Center and fit PCA separately. Use eight dimensions for the main analysis. Project the head's OV product between these bases.

For each verb, fit ridge regression on 24 edges, tune on four and evaluate on four. At width 31 the reported probe score still uses held-out edges, but the residual uses an all-edge refit because the training vectors cannot span 31 dimensions. Treat that residual as descriptive. Across clean runs the mean held-out edge retrieval was 1.25%, 3.12% and 2.19% at widths 8, 16 and 31. Uniform guessing is 3.125%. These operators are unreliable. An apparently good commutation score alone carries little weight.

- **Individual heads.** For each checkpoint compare the lowest residual among active heads retrieving at least one validation pair against 1,000 corresponding searches over spectrum-matched random maps. Three final candidates passed this residual screen (A2, B0 and E1). Each retrieved zero of eight test pairs. The clean mean residual with the two Y verbs exchanged was .731, close to .728 with the correct verbs. An anchor-fitted orthogonal baseline averaged 2.5% validation retrieval in A.
- **Groups.** Select the most similar pair of flattened attention patterns in each layer. In A, mean residuals were .732 for those pairs, .727 for random pairs and .724 for full layers. The group null holds observed routing fixed and resamples OV. The [group tables](results/A0-groups.csv) also give retrieval from actual writes. A summed matrix alone omits routing differences.
- **Self-intertwining.** Align identity outputs to source inputs on training entities by orthogonal Procrustes. Mean self residuals in A were .668 for X and .673 for Y. Validation alignment retrieval was 12.5% and 15%. Poor relation estimates prevent interpreting those lower residuals as proof of internal symmetry.
- **Fourier analysis.** The strongest nonconstant frequency accounted for 13.05% of nonconstant write energy on average in A versus 12.94% after index shuffling. [Spectra](results/A0-modes.csv) include whole layers and single-head omissions. We found little evidence of clean frequency specialization by this measure.
- **Interventions.** In A, removing the selected write changed mean correct-answer log probability by +.157 nats, compared with +.378 for the nearest-energy control, +.505 for the selected pair and +.552 for a random pair. Accuracy was already at the floor. Restoring writes reproduced original logits exactly. In summary.csv the sign convention is original minus intervened. The [effect tables](results/A0-effects.csv) include shifts of routing positions, sign-randomized OV, individual pair members and layer removals.

A [worked example](results/trace.json) has source token 10 in the second position, distractor 58, operation 67 and selector 69. Layer 3 head 1 put .368 of its attention on the source. The model returned token 30 from the source vocabulary. The answer was 63.

## 4. Held-out regions and exceptions

E replaces the ring with eight regions of four roles. One relation cycles locally. The second links corresponding roles in the next region, with one Y destination per region redirected. Five whole regions supply anchors, one supplies validation and two supply test. Mean residual was .738 on local edges and .745 on external edges. A frequency predictor trained on translation answers cannot emit a held-out name and also scores zero. Even giving a predictor the correct role and choosing uniformly among eight regions would yield 12.5% expected accuracy.

A [separate five-seed test](regions.py) adds two function queries per entity. In every region six of the eight function slots request the paired name, one has a visible absence marker and one has an unmarked absence. The output for absence is token 71. Train for 1,500 updates on within-world relations and X-to-Y queries from the five training regions. This smaller test isolates exception behavior. It uses two query types shared across entities, a simplification of ex10's overlapping semantic domains.

The models fit all 200 training queries. Across the ten held-out regions they recognized all 10 marked absences and 4 of 10 unmarked absences. They also predicted absence on 17 of 60 genuine matches and recovered none of the 60 names. A marker can support an abstention rule even when translation fails. These counts give no evidence that the models inferred the unmarked exceptions from structure.

## 5. Is any information left in the answer rankings?

This follow-up was prompted by the clean failure. On fresh clean prompts in A, the final model copied the source name 29.73% of the time and returned a name in the requested domain only 4.26% of the time. Even forcing the correct domain gave 2.62% accuracy. Restricting further to the 12 names unused as translation targets gave 16.41% in the initial randomized-position diagnostic. This supplies substantial information externally.

For a [balanced check](restriction.py), evaluate both source positions, both directions and all eight test pairs. Keep the four validation names among the candidates. For each of 100,000 null draws, independently permute the eight test correspondences within each seed, using the same bijection in both directions and both templates. The one-sided p-value measures how often the randomized mean equals or beats the observed mean. This conditions on which answers were predicted, so its expectation can differ from uniform guessing at 1/12.

| Cohort | World | Full vocabulary | Restricted accuracy | Permutation mean | p |
|---|---|---:|---:|---:|---:|
| [Exploratory seeds 0–4](results/restriction.csv) | Clean | 0% | 16.25% | 8.67% | .0054 |
| Same | Random pairing | 0% | 5.63% | 7.26% | .785 |
| [Fresh seeds 5–9](results/replication.csv) | Clean | 0% | 13.13% | 9.68% | .144 |
| Same | Random pairing | 0% | 5.63% | 8.35% | .877 |

We fixed the rule and trained ten more models for the [replication](replicate.py). Only behavior was tested in these extra runs. The clean result stayed in the same direction but failed to clear the 5% threshold in the fresh sample. Treat the ranking effect as tentative. The unrestricted failure replicated.

## Interpretation and next experiment

The relation questions can be solved by memorizing separate tables. Repeating those questions never requires composing a translation with a step. One decisive follow-up would train on many independently relabeled rings with anchors in each prompt and evaluate on an entirely fresh ring. Require successful transfer before asking which heads implement it. Keep the full-vocabulary score primary and specify any constrained decoding test before training.

[Verification](verify.py) checks the splits, pairings, checkpoint coverage, head records and control outputs. Recomputing the compiled control and the complete A0 analysis from saved weights reproduced the control JSON, all five A0 CSVs and aggregate summary byte for byte.

## Could intertwiners emerge at scale?

The clean models fit every training translation by update 500. At update 10,000 they still missed every clean held-out translation. We tested one model size and stopped there. We leave open the possibility that generalization could emerge much later, after a long period of memorization. This pattern is called *grokking*. Whether an approximate intertwiner would emerge around the same time is a separate question.

> **Hypothesis.** Intertwiners may emerge spontaneously when storing individual relationships becomes more costly than representing the structure they share.

On a clean ring, one anchor and the step operation determine every translation. Once the model can follow a step in either world, it could reuse that ability to translate many more positions. The larger the ring, the more entries a separate translation table needs. But following the ring one step at a time also costs computation. A compact description of the solution gives no guarantee that a fixed-depth transformer can execute it efficiently or that gradient descent will find it.

That distinction makes the kind of scale important. Wider heads could carry higher-rank maps, more heads could divide the work, and greater depth could support composition. More capacity could also make memorization easier. My strongest reason to expect abstraction comes from increasing the number and diversity of worlds that share a rule. A fresh vocabulary makes an old lookup table less useful while leaving the procedure for following an analogy intact.

A future study could vary model size, training duration and world diversity independently. Keep checkpoints long after training accuracy saturates. If held-out accuracy rises, check whether a relation-preserving map appears before, during or after that rise, and whether removing it impairs transfer. [Ex14](../ex14/EXPERIMENT.md) can supply a known structural solution for comparison. The compiled control here already shows why that comparison should include groups of heads as well as individual heads.
