# Review of *Relationships Before Representations*

Reviewed 28 December 2026 · [Manuscript](relationships-before-representations.md) · [PDF](relationships-before-representations.pdf) · [Notebook](plots.py)

## Recommendation

Publish as a progress report after a focused revision. The strongest result is the contrast between the spaces in Table 4. With the same 128 vocabulary coordinates per word, the story space preserves topical retrieval but gives 52.15% on direction. The joint space reaches 65.45% on direction while retaining 57.52% on missing links, close to the story space's 57.56%. At 64 coordinates, the immediate space wins on direction. Keep that reversal. It tells readers when the choice of representation matters.

I checked the numerical cells in all four Markdown tables against the saved JSON, reviewed the construction and scoring code, inspected the PDF text and page bounds, and ran Marimo's checker. The tabulated values agree at the printed precision. I did not rebuild the models or replicate the split. Replication can remain future work.

## Fix before sharing

1. **Page 3 loses half of Table 1.** The PDF cuts off the heading for direct truncation and its values. Both cosine columns and directed order are beyond the page. This hides the strongest comparator. Split the table into a reconstruction and retrieval panel and a missing-link comparison panel, repeating rank. Move the direction sweep to §4 if necessary. Check that the exported PDF shows 60.88%, 64.94% and 72.52% in the rank-64 results. On page 2, step 4 also runs into the last line of step 3. Give it a separate paragraph and check the square root in the attention scaling.
2. **The companion notebook has a conflicting definition.** Marimo flags `ax` in [plots.py](plots.py#L102) and the loop at line 146. Use cell-local names such as `_heat_ax` and `_bar_ax`. Run `uv run --with marimo --with matplotlib marimo check plots.py`, then open `just notebook` and verify all three figures. The plotted values are hand-entered. Read the JSON files directly to prevent future drift.
3. **Give readers a clean checkout recipe.** The last paragraph suggests testing before construction. Several tests load ignored weights. Specify the TinyStories input file (`samples/data00.json`), how to obtain the exact shard, and the ex105 split and vocabulary procedure. Run the parent first because ex106a reads its weights. From ex106, the intended order is

   ```bash
   for dir in . ex106a ex106b ex106c ex106d ex106e ex106f; do
       (cd "$dir" && just cc-run && just cc-test) || exit 1
   done
   ```

## The main scientific revision

**Separate the exact geometric restriction from the measured loss of direction.** The abstract says the chosen relationships “determine” what heads can recover. Section 4 attributes the observed result entirely to linear algebra. There are two claims here.

- For fixed $E$, the row and column spaces of $EBE^T$ lie in the column space of $E$. If $P=EE^+$, the least-squares fit in §4 is $PTP$. This identity makes the constraint tangible. An invertible change of basis leaves the family unchanged.
- The 52.10% is the reversal accuracy of that particular least-squares fit. Minimizing squared reconstruction error need not maximize reversal accuracy. An asymmetric $B$ can express direction even with an embedding built from unordered data. The experiment does not upper-bound every such readout. The direct rank-64 control also has more parameters.

Suggested wording for the abstract and §4:

> The relationships used to construct the shared embedding constrain which score matrices a bilinear head can represent. On TinyStories, fitting an ordered relation by least squares in a frozen story space yielded 52.10% reversal accuracy. A rank-64 factorization free to choose its source and destination spaces reached 72.52%.

This wording preserves the finding while making the hypothesis testable with other readout objectives.

## Clarify the measurements

- **§2, what the head attends to.** Put “vocabulary attention” in the abstract. Each context word scores a fixed bank of vocabulary keys. For the four-head generator, the lag bands select context positions externally. It averages logits first and samples after masking and restricting to the top 16. A reader expecting attention over positions in a sequence will otherwise infer a different architecture. Restrict the averaging description to ex106b–d. The original stream uses a fixed prompt anchor.
- **§§2–3, what SVD optimizes.** The first truncation minimizes squared error on centered logits. The second minimizes squared error on concatenated query and key factors. Neither directly optimizes TV, reversal accuracy or retrieval. Define the cosine baselines as row cosine on $U_d\Sigma_d$ and mention the zero diagonal of the story matrix. The “Full” row uses the original matrices directly. Label it “Uncompressed” so readers can distinguish it from a fitted head.
- **§3, the 50% comparison.** The targeted task is a two-cue choice between candidates. The full direct table ties by construction. Put the 64.94% PPMI cosine result alongside the 60.74% head score in the abstract. The interesting observation is that truncation makes indirect associations available through a direct score. The 60.88% before sharing puts the gain upstream of the shared embedding. Keep the exploratory sampling caveat.
- **§§4–5, what direction means.** Adding a constant to row $u$ leaves its softmax unchanged but shifts the reversal margin by $c_u-c_v$. State this at the first reversal table. Ex106a uses raw shrunk PPMI. Ex106b and f start from centered targets, then evaluate reconstructed scores without recentering after the shared projection. Describe these as scores derived from centered targets. The 89.57% result measures ranking against reversal on eligible pairs. It is not next-word accuracy.
- **§5, what was held fixed.** Describe how [ex106f](ex106f/compare.py) builds each basis and projects the same four pairs of query and key factors into it. “Story alone” refers to the source of the vocabulary basis. Its readouts still use ordered targets. The basis uses the full vocabulary here, unlike §4. Call the head differences “specialization under specified lag bands” since the bands were assigned in advance. In Table 3 the best unseen score is **59.32%** for lag 6–16. The bold 58.94% in the last row is lower.
- **§6, the whale example.** Keep both samples. “Shows what long-range context adds” overstates the comparison. A three-word prompt cannot activate the 6–16 head initially. The 1–64 head initially sees only three words. Adding heads changes the score functions and the sampled prefix, so the example cannot isolate the effect of distant context. Say that the multi-head sample evokes the book's taxonomy. “Book format” is more accurate than “bookbinding format.”
- **§7, error range.** The stated TV range of 0.54–0.85 omits the rank-512 value of 0.2793 and the uncompressed reference. Give separate ranges for Table 1's truncated shared heads (0.2793–0.6559) and Table 4's matched-budget means (0.7912–0.8460).

## Editorial priorities

Lead with the two word-pair questions and carry one example through the construction. Replace the claim about what “standard representation learning” does with a short account of the closest prior approaches. The manuscript currently lacks references. Cite the TinyStories release, the actual literary editions, distributional PPMI and SVD, scaled dot-product attention, and prior work on constructing attention from specified relationships. Separate the established ingredients from this study's comparison of shared spaces.

Move experiment IDs into table captions or a reproduction index. Replace “exact geometric trade-off” with “trade-off observed on this split.” Keep Table 4's vocabulary-only budget caveat and report the 128-coordinate directional lead over independent slices as **1.57 percentage points**. It is a descriptive difference on one split.

The paper can close with a practical design consequence. If several ordered relationships must be accessible to linear projections, include them when choosing the shared basis and measure what survives the projection. The present evidence supports that advice for this construction. Coherent generation and passage recognition remain separate questions.
