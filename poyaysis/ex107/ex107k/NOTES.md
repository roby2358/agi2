# ex107k · Where is the seam?

## Hypothesis before measurement

A good continuation should read like the middle of an uninterrupted story. If there is an abrupt loss of support right at the join, a reader could guess where two passages were spliced. Compare the join with other possible cuts instead of rewarding the largest absolute score. I expect this to help against unrelated fluent text but to reward some shuffles whose internal cuts are especially bad.

## Plan

For each of the four ex107 heads, give every cut a score using only the previous 12 tokens, with lag weights matching the active band. Take the mean head logit of the first word across each cut. Compare the actual cut to the other cuts in the first half of the answer and the end of the call. A second version includes three incoming words. Compare absolute join support, weakest incoming transition, and a composite. For the composite, combine ex107's all-pairs boundary score, broad mean correspondence, and the weakest transition in the answer. Scale each by its genuine construction standard deviation and average. Subtract excess contiguous copying above three words. Fix all choices before measurement.

The copying term is a literal control. Report it separately so that a good copy score cannot masquerade as semantic understanding.

## Results

The seam hypothesis failed. Comparing a cut with cuts nearby did worse than scoring it alone on later passages (82.18% versus 84.29%) and shuffled responses (62.64% versus 80.07%). With the first answer word fixed, the absolute score must tie, but the relative score actually favors the alternative (43.64% correct). The other cuts supply information about how predictable the answer is internally. A very poor answer can make its first transition look good by comparison.

The three-word version rose to 54.24% on fixed openings, but fell to 69.46% against later text. The composite combining the ex107 join, T4 and weakest transition did better on shuffles (92.89%) than the join alone (83.79%), while sacrificing later-text recognition (80.90% versus 86.68%). Subtracting one point per copied word beyond a three-word run eliminated copy errors here. This is a direct detector for the specific test.

The twelve reference cuts start six positions before the boundary and end five positions after it. Each uses context up to twelve words back. For the composite we estimated means and standard deviations on 4,000 construction windows. See [full results](results.json) and [poem](POEM.md). Run `just cc-study ex107k` from the parent.
