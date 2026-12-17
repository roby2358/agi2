# Geometric analogy

Run from this directory with uv. The default demo uses seed 0 and anchors King, Kingdom and Decree. The sweep overwrites results.

```sh
uv run experiment.py
uv run experiment.py --trials 100 --workers 8
uv run --with numpy --with scipy python -m unittest
```

The recorded run used Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2.

## Findings

Mean top-1 accuracy (%) over 100 paired trials at eight dimensions and three random anchors.

| Rewired | Random | Anchor LS | Procrustes | Aligned | Mismatched |
|---|---:|---:|---:|---:|---:|
| 0% | 2.66 | 15.51 | 20.37 | 99.97 | 6.75 |
| 5% | 3.03 | 5.27 | 8.82 | 8.45 | 5.92 |
| 10% | 2.66 | 3.19 | 6.68 | 6.82 | 5.32 |
| 20% | 2.82 | 1.72 | 4.05 | 5.13 | 4.37 |
| 30% | 2.34 | 1.27 | 3.55 | 4.66 | 4.21 |

Aligned relations beat B, C and E in mean top-1 in 27 of 28 clean settings and 53 of 112 noisy settings. These are descriptive wins across correlated settings. At 5% above, D minus C is −0.37 percentage points with paired standard error 0.68 points. The experiment supports recovery on exact copies. Consistent improvement under noise remains unproven.

![Four plots of correspondence recovery and constraint rank](results/analogy.png)

With three anchors and eight dimensions, the mean numerical nullity on clean graphs falls from 40 to 16.10 after governs, 6.32 after contains and zero after seven types. The diagnostic uses singular values above 1e-7 times the largest, excluding regularization. Full rank establishes uniqueness of the least-squares minimizer. Accuracy must still be measured separately.

## Protocol

- Each seed generates 41 entities, ten directed relation types and randomized visits. Two copies receive independent ID and label permutations. Rewire a nested random subset of target destinations, preserving sources and relation counts. This can break semantic rules. Even a few edits affect many three-step walks. These worlds share a template and test transfer under known relation pairings.
- Count all walks of lengths 1–3, including reverse steps with distinct labels and immediate returns. Apply log(1 + count) and independent uncentered SVD. Use U times singular values, truncated at 4, 8, 12 or 16. Fit ridge operators with alpha 0.01. Demo operator scores use training facts with one destination per source for that relation.
- Use nested random anchor sets of sizes 1, 2, 3, 5, 8, 12 and 16. A predicts a random permutation. B uses minimum-norm least squares. C randomly completes unconstrained orthogonal directions. D and E solve the regularized normal equations with relation weight 1 and ridge 1e-5. E uses a derangement of the supplied relation pairing.
- Search all 41 candidates by cosine, averaging ranks' metric contributions over ties at ten decimals. Exclude anchors and repeated clean source feature rows from queries. Normalized error divides the stacked Frobenius residual by the sum of the two stacked path norms, using correct pairs for every linear method.
- [Summary](results/summary.csv) includes paired differences against D and standard errors across seeds. [Raw scores](results/scores.csv) and [dimensions](results/dimensions.csv) retain trial data. All configurations share seeds 0–99.

The next useful control is to compare one-, two- and three-step features under identical rewiring. This would test how much sensitivity comes from propagation through long walks. Within-domain fact prediction and discovering unknown relation pairings remain separate follow-ups.
