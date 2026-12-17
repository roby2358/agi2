# ex13 — Do small trained transformers learn intertwiners?

**Status** — Proposed experiment.

Can ordinary next-token training produce an attention head that carries a relational structure from one representation to another? If we find such a head, does the model actually use it to answer analogy questions?

[Ex08](../ex08/NOTES.md) solved for a map given relations. Here we train a model without an intertwining loss, freeze it, and ask whether any learned map satisfies the same equations. [Ex14](../ex14/EXPERIMENT.md) supplies a positive control by constructing the map directly.

## 1. Build a world with a known answer

Start with 32 positions on a ring. Give each position two unrelated token names, one in X and one in Y. Randomly permute both vocabularies. The hidden pairing sends each X position to the Y position with the same index. Use two directed relations, step (i → i + 1 modulo 32) and reflect (i → −i modulo 32). In the permuted one-hot bases the pairing P satisfies

$$P T_{X,r}=T_{Y,r}P.$$

The two operations do not commute with each other. Check both equations and verify that a randomly shuffled pairing usually fails them. The equations alone can admit several maps. Score recovery of the intended pairing separately.

Train on within-world relation questions for all positions and cross-world translation questions for 20 positions. Reserve four other pairings for validation and eight for testing. Hold out both directions of each reserved pairing, including any paraphrases that disclose the answer. Keep within-world edges visible. Record whether training anchors uniquely determine the intended permutation among graph isomorphisms.

Example after replacing opaque tokens with readable names for inspection only

```text
X07 step       ?  X08
Y07 reflect    ?  Y25
X07 translate  ?  Y07
```

Interleave unrelated entity tokens in tagged distractor positions. Randomize source position, distractors and template independently of the answer. Include a clean single-source condition. Repeat with 5% and 20% of Y relation destinations rewired while keeping translation labels fixed. Save the graph, splits and generator seeds.

## 2. Train and instrument

Adapt the causal GPT in [ex05](../ex05/trained_gpt.py) to the new vocabulary. Start with four layers, width 72, eight heads, head width nine, and zero dropout. Run five independent seeds. Use answer-token cross-entropy, AdamW, batch size 64 and learning rate 0.0003 for 10,000 updates. Save initialization and checkpoints at 100, 500, 1,000, 3,000 and 10,000 updates. Choose checkpoints by validation accuracy, breaking ties by lower validation loss. Report train, validation and test accuracy separately for each task.

For column vectors, the contribution from head h at query position i is

$$o_i^h=\sum_j \alpha_{ij}^h F_h z_j, \qquad F_h=W_O^{(h)} W_V^{(h)}.$$

Extract the value rows and matching output columns from the packed projections. Use the actual input to the value projection, including pre-normalization. Account for bias separately. Confirm that summing reconstructed heads plus any shared bias reproduces the recorded attention output before the residual addition. Record attention mass on the source separately from the OV analysis.

## 3. Test the equation in the correct coordinates

The head reads normalized input vectors and writes residual updates. A token permutation cannot simply be multiplied into a width-72 head matrix.

1. Collect source vectors at the tagged entity and target residual vectors at the answer query immediately after attention, before the MLP. Obtain target prototypes from independent within-Y identification prompts with the Y entity visible. Include these identity prompts symmetrically during training. Never use the correct translation token as input to a translation probe.
2. Average over balanced contexts, center within each domain, and fit separate orthonormal PCA bases U and V on calibration prompts. Start at eight dimensions and report retained variance. Estimate each relation operator by ridge regression on projected within-domain edge pairs. Hold out edges for operator validation. Choose ridge strength on validation edges only. Use fresh contexts for scoring.
3. Form the reduced head map M = Vᵀ F_h U. For each relation compute

$$e_r=\frac{\|M T_{X,r}-T_{Y,r}M\|_F}{\|M T_{X,r}\|_F+\|T_{Y,r}M\|_F}.$$

Report both denominator terms, singular values, energy retained in V and held-out operator accuracy. Treat negligible action as inconclusive. Compare mapped X prototypes against all Y prototypes by cosine retrieval on unseen pairings. Also test actual attention-weighted writes. A low residual alone does not identify the desired map.

## 4. Controls and causal tests

- Compare initialization, 1,000 random maps with matched singular values, shuffled Y relation assignments and a supervised alignment fitted on training anchors. Verify the analysis on the compiled control in ex14.
- Select heads by validation residual among active heads with above-chance validation retrieval. Compare the best score against the distribution of best scores from equally many random heads. Keep test labels sealed until selection is complete.
- Zero the selected head's write at the query. Compare changes in held-out translation accuracy and correct-answer log probability against equal-energy control heads and within-domain tasks. Restore the recorded clean write to check the intervention.
- Keep attention weights fixed while replacing OV with a spectrum-matched random map. Separately shuffle attention over eligible positions with OV fixed. Test sums of heads sharing a routing pattern if individual heads fail. Label this last analysis exploratory.

## 5. Decision and record

Report each seed, paired changes and uncertainty across seeds. Evidence for a useful learned intertwiner requires reliable relation probes, residual below the fifth percentile of the selection-matched null, above-chance held-out retrieval, and a larger translation deficit than matched ablations. Report how often these conditions coincide in the same head.

If the model fails the task, the mechanistic question remains open. If it succeeds while individual heads fail the tests, investigate distributed computation across heads, MLPs and residual paths. A failed linear probe can also hide a real computation.

Save checkpoint metrics, head scores, intervention results, a training-trajectory plot and a worked prompt trace. Write observations in NOTES.md after running.
