# ex13 — Do small trained transformers learn intertwiners?

**Status** — Run completed. See [NOTES.md](NOTES.md) for results, limitations and deviations from this plan.

Can ordinary next-token training produce an attention head that carries a relational structure from one representation to another? If we find such a head, does the model actually use it to answer analogy questions?

[Ex08](../ex08/NOTES.md) solved for a map given relations. Here we train a model without an intertwining loss, freeze it, and ask whether any learned map satisfies the same equations. [Ex14](../ex14/EXPERIMENT.md) supplies a positive control by constructing the map directly.

## Run order

| Stage | Question |
|---|---|
| ex14a | Can the instruments recover a deliberately compiled map in one wide head and across narrow heads? |
| ex13a | Does the trained model generalize on the clean ring? |
| ex13b | When do structural preservation and generalization emerge during training? |
| ex13c | What survives corruption, random translation labels and within-domain tests? |
| ex13d | Do the findings transfer to a world with overlapping roles and imperfect symmetries? |
| ex14b | Can the general compiler reproduce the mechanisms we identified? |

Run the minimal [ex14](../ex14/EXPERIMENT.md) control first. Check direct extraction in known coordinates, then repeat with the fitted probes used for trained models. Include a deliberately misrouted head to distinguish correct weights from correct execution. If a probe misses the planted computation, diagnose its sensitivity before interpreting negative results from trained models.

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

Step and reflection generate the dihedral group of the 32-gon (64 elements). A permutation commuting with step must be a rotation. Commuting with reflection restricts that rotation to zero or a half-turn. One clean anchor therefore distinguishes the two. This gives us a check on the generator and a reason to examine Fourier modes.

### Four matched conditions

| World | Within-domain relations | Translation labels |
|---|---|---|
| A | Clean | Intended pairing |
| B | 5% Y destination rewiring | Intended pairing |
| C | 20% Y destination rewiring | Intended pairing |
| D | Clean | Independent random bijection |

For D, preserve the inverse pairing and split by the new pairs. Verify that the bijection breaks the relation equations. Match initialization, question counts, source splits and prompt templates across conditions within each seed. Report the realized fraction of violated equations on individual vertices. D tests arbitrary label memorization separately from graph damage. Compare training fit as well as generalization so that a failure to optimize is visible.

## 2. Train and instrument

Adapt the causal GPT in [ex05](../ex05/trained_gpt.py) to the new vocabulary. Start with four layers, width 72, eight heads, head width nine, and zero dropout. Run five independent seeds. Use answer-token cross-entropy, AdamW, batch size 64 and learning rate 0.0003 for 10,000 updates. Save initialization and checkpoints at 100, 500, 1,000, 3,000 and 10,000 updates. Choose checkpoints by validation accuracy, breaking ties by lower validation loss. Report train, validation and test accuracy separately for each task.

For column vectors, the contribution from head h at query position i is

$$o_i^h=\sum_j \alpha_{ij}^h F_h z_j, \qquad F_h=W_O^{(h)} W_V^{(h)}.$$

Extract the value rows and matching output columns from the packed projections. Use the actual input to the value projection, including pre-normalization. Account for bias separately. Confirm that summing reconstructed heads plus any shared bias reproduces the recorded attention output before the residual addition. Record attention mass on the source separately from the OV analysis.

### Watch the computation emerge

At every saved checkpoint record training translation accuracy, unseen validation translation accuracy, per-relation residuals from section 3 and effective OV rank for every head. Define effective rank as exp of the entropy of normalized singular values, with rank zero for the zero matrix. Save the spectra too. Plot aligned panels over updates, with one trace per seed. Track fixed head identities alongside the best head at each checkpoint so a change of winner cannot masquerade as learning.

Record the first checkpoint reaching 95% training accuracy, the first passing the structural null test, and the first showing above-chance validation retrieval or translation. Report ties at checkpoint resolution and mark unreached milestones explicitly. With only four validation pairs, show individual outcomes and treat timing as exploratory. Keep test pairs sealed until selection is complete.

| Observed sequence | Follow-up |
|---|---|
| Training fit precedes structural evidence | Check whether early memorization gives way to a reusable map. |
| Structural evidence precedes generalization | Ablate the candidate at checkpoints on both sides of the transition. |
| Both appear together | Sample more densely around that interval before inferring an order. |
| Generalization alone | Test groups, routing and probe sensitivity. |
| Structural evidence alone | Check for the wrong symmetry, weak writes or incorrect routing. |

## 3. Test the equation in the correct coordinates

The head reads normalized input vectors and writes residual updates. A token permutation cannot simply be multiplied into a width-72 head matrix.

1. Collect source vectors at the tagged entity and target residual vectors at the answer query immediately after attention, before the MLP. Obtain target prototypes from independent within-Y identification prompts with the Y entity visible. Include these identity prompts symmetrically during training. Never use the correct translation token as input to a translation probe.
2. Average over balanced contexts, center within each domain, and fit separate orthonormal PCA bases U and V on calibration prompts. Start at eight dimensions and report retained variance. Estimate each relation operator by ridge regression on projected within-domain edge pairs. Hold out edges for operator validation. Choose ridge strength on validation edges only. Use fresh contexts for scoring.
3. Form the reduced head map M = Vᵀ F_h U. For each relation compute

$$e_r=\frac{\|M T_{X,r}-T_{Y,r}M\|_F}{\|M T_{X,r}\|_F+\|T_{Y,r}M\|_F}.$$

Report both denominator terms, singular values, energy retained in V and held-out operator accuracy. Treat negligible action as inconclusive. Compare mapped X prototypes against all Y prototypes by cosine retrieval on unseen pairings. Also test actual attention-weighted writes. A low residual alone does not identify the desired map.

### Within-domain self-intertwining

Repeat the analysis separately in X and Y. Use paired calibration examples of the same entity to align the input and write coordinates by orthogonal Procrustes. If A maps write coordinates back to input coordinates, test whether H = AM satisfies

$$H T_r \approx T_r H.$$

Validate A on held-out entities and check whether it aligns the two estimates of each relation. If alignment fails, report the two-space measurement separately. Exclude near-zero action and report distance to the best scalar identity, since every scalar identity commutes trivially. Compare head identities and layer depths for within-domain symmetry and cross-domain translation. Test the same interventions on both tasks.

### Distributed maps and invariant subspaces

Each head has rank at most nine. An exact rank-32 permutation in the original one-hot space requires at least four such heads under shared routing. The bound changes for a reduced representation. A single head can cover the entire eight-dimensional probe. Repeat at 16 and 31 dimensions where calibration rank permits, reporting operator reliability at each width. Centering removes the constant mode.

Group heads within a layer by similarity of attention distributions on calibration prompts. For shared routing test the sum of OV maps. For differing routes measure the sum of actual attention-weighted writes per prompt. Compare individual heads, groups, the whole layer and equal-size random groups. Ablate groups jointly and leave out one member at a time.

Use the hidden ring indices for analysis only. Project entity-indexed activations and writes onto real sine/cosine pairs for frequencies 1–15, with constant and alternating modes scored separately. Step rotates each pair and reflection reverses its sine coordinate. Measure energy per mode, preservation across domains and the effect of removing each head on mode recovery. Compare against shuffled ring indices. Look for complementary frequency coverage across heads, including cases where the group intertwines even though its members do not.

## 4. Controls and causal tests

- Compare initialization, 1,000 random maps with matched singular values, shuffled Y relation assignments and a supervised alignment fitted on training anchors. Verify the analysis on the compiled control in ex14.
- Select heads by validation residual among active heads with above-chance validation retrieval. Compare the best score against the distribution of best scores from equally many random heads. Keep test labels sealed until selection is complete.
- Zero the selected head's write at the query. Compare changes in held-out translation accuracy and correct-answer log probability against equal-energy control heads and within-domain tasks. Restore the recorded clean write to check the intervention.
- Keep attention weights fixed while replacing OV with a spectrum-matched random map. Separately shuffle attention over eligible positions with OV fixed. Run the group analysis even when individual heads pass. Label frequency and group searches exploratory and repeat group selection in the random controls.

## 5. Transfer to a richer world

Adapt the repeated regions of [ex09](../ex09/NOTES.md) and the overlapping functions of [ex10](../ex10/NOTES.md). Build paired worlds with scrambled entity names, shared typed relations, repeated regional roles and entities serving multiple functions. Give selected regions unique external links and introduce marked and unmarked exceptions as in [ex12](../ex12/NOTES.md). Save the intended local correspondences and the facts that violate them for evaluation only.

Train on within-world facts and a subset of translation pairs. Hold out entire regions of translations in both directions while keeping their internal facts visible. Use only questions with a unique target or score against the full admissible answer set. Compare local and global residuals, transfer accuracy on shared roles, and false transfers at exceptions. Include shuffled correspondences and a role-frequency baseline. Check whether heads specialize by relation, region or depth. Keep the ring conclusions separate from this replication.

## 6. Decision and record

Report each seed, paired changes and uncertainty across seeds. Evidence for a useful learned intertwiner requires reliable relation probes, residual below the fifth percentile of the selection-matched null, above-chance held-out retrieval, and a larger translation deficit than matched ablations. Report how often these conditions coincide in the same head.

If the model fails the task, the mechanistic question remains open. If it succeeds while individual heads fail the tests, investigate distributed computation across heads, MLPs and residual paths. A failed linear probe can also hide a real computation.

Save checkpoint metrics, head scores, intervention results, a training-trajectory plot and a worked prompt trace. Write observations in NOTES.md after running.
