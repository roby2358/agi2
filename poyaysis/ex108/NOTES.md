# ex108 · Can a fuzzy solver carry an idea forward?

## Hypothesis before measurement

Adding length-specific semantic satisfaction to directional scores should increase topic retention on unseen prompts. A soft upper bound on correspondence should reduce repetition without sacrificing most of that gain. The hard test is whether the writing improves. A solver can satisfy a topical score with a list of related nouns.

## Plan

Freeze ex107's four transforms. Estimate profiles for answer lengths 1–12 from the first 12,000 eligible construction stories, using 24-word calls. Sample twelve words for the first 300 eligible evaluation calls, one deterministic seed per call shared across conditions. Read the first ten examples from every condition. Use the rest of the held-out partition after the evaluation slice for independent counts.

- A runs ex106b unchanged, including its ban on reusing words.
- B proposes the top 32 by the four active lag votes and scores direction only, allowing reuse. Give the immediate vote half the weight and the combined vote half.
- C adds a semantic preference for high but saturating percentiles under each genuine profile. Weight heads by their positive genuine-minus-shifted mean separation.
- D adds soft exclusion above the usual four-head average. Membership halves at the genuine 99th percentile. Apply no literal repetition ban to B–D.

Compare D with A as systems. B to C and C to D isolate individual constraints. Check independent story association, adjacent word probability, repetition and calibration. Include the actual continuation as a descriptive reference. No tuning on evaluation prompts.

## What the solver calculates

Each head maps a vocabulary embedding x to xT. The solver keeps a sum of these vectors for the call and a running sum for the answer. For each proposed token it adds that token's vector temporarily, then takes cosine against the call sum. Normalizing sums gives the same cosine as normalizing means.

For each answer length and head, convert the cosine to percentile fraction p in the construction examples. Give it membership 0.05 + 0.95 min(p/0.90, 1). Support is the weighted geometric mean of these memberships. A head's weight is proportional to its positive mean cosine gap between genuine and cyclically shifted answers. For exclusion use a decreasing sigmoid of the four-head mean cosine. It passes 95% at the genuine 95th percentile and 50% at the 99th.

B–D take the top 32 known words by average active head logit. B samples in proportion to the exponential of the directional score. C multiplies those weights by support. D also multiplies by exclusion. Normalize after multiplication. One sampled word commits the state. No lookahead or gradient updates. The cutoffs, sampling rules and score combination are design choices. The percentile values and relative head weights come from the corpus.

## Measurements

For each call, compare its generated content words with call content words using count-shrunk positive PMI from 9,500 separate evaluation stories. Subtract association with the preceding call, wrapping around. The diagonal contributes zero. Average over all twelve generated positions, giving function words and unknowns zero contribution. Ending uses only positions 9–12. This topical measure rewards lists of associations and depends on content-word frequency. It cannot measure whether the events make sense.

Bits per token is average negative log2 bigram probability under the same reference stories, with ten pseudo-observations distributed according to the smoothed successor unigram. Include the join with the call. Lower means more typical adjacent pairs. Repeated pairs count every emitted transition already present in the call or answer so far. Profile error averages absolute differences from the four genuine mean cosines at length twelve.

| Condition | Topic ↑ | Ending ↑ | Bits ↓ | Repeated pairs | Profile error |
|---|---:|---:|---:|---:|---:|
| A · ex106b | .0461 | .0431 | 9.24 | 0.00% | .224 |
| B · direction | .0165 | .0068 | 7.95 | 0.69% | .225 |
| C · plus support | .0306 | .0190 | 7.90 | 0.69% | .177 |
| D · plus exclusion | .0313 | .0219 | 7.91 | 0.69% | .179 |
| Actual continuation | .0421 | .0384 | 6.08 | 6.67% | .201 |

The semantic term improved topic by .0141 over B (paired SE .0033), including .0122 over the last four words (SE .0049). D still trailed A by .0147 (SE .0063) while reducing bigram cost by 1.33 bits (SE .13). A and B differ in shortlist size, directional weighting and reuse policy, so this difference cannot identify a single cause. Errors describe variation across 300 calls on one split and one seed per call. The study reuses the ex107 partition.

**The exclusion hypothesis received no clear support.** C and D have identical aggregate pair repetition. None of B–D finished above the length-12 ceiling. The real continuations reuse content from the call in 9.44% of positions, compared with 2.14% in D. We may need more selective reuse. C and D score closer to the average profile than actual continuations do, an illustration of why proximity to a mean makes a poor definition of quality.

## Reading the first ten calls

I read the first ten outputs of each condition alongside the original endings. This is a qualitative, unblinded review. C and D gave identical text for all ten. No D sample sustained the events across the full twelve words. The first few words sometimes belong in the story.

| Call | Observation |
|---|---|
| Lily stays outside | A moves to cookies. B invents Timmy. C and D offer candy and cocoa. Nobody follows the rain. |
| Spot at the road | C and D introduce a truck, then wander into a forest. A and B lose the danger immediately. |
| Slide | C and D complete “they see a” with “silly cat”, then switch speakers. |
| Fin draws a picture | All four begin with “money”. The actual picture is of a larger fish. |
| Little door | A retrieves a chest and coins. B repeats “where” three times. C and D lose the door. |
| Tom falls | B supplies “into the forest” and C and D “into the river”. They retrieve injury language without forming the next event. |
| Lost ball | After “mr” all four supply animals. None recovers the yard or the lost ball. |
| Timmy tells his mother | C and D repeat “timmy smiled” instead of explaining his distress. |
| Painting the house | All four begin “put”. None develops the scene. |
| Creative nest | A has the strongest associations, including tree, beak and feathers. C and D produce bird-related names and drift. |

Across the full 300 calls, exclusion changed 37 continuations. In an exploratory check after reading the samples, I fed the actual preceding words into the proposal step at every position. The top 32 contained the observed next word 1,907 times in 3,469 known positions (54.97%), including 639 of 1,302 known content positions (49.08%). Many alternatives can be valid. This measures access to the observed path, not a ceiling on coherent writing.

Next isolate proposal coverage from ranking. On genuine prefixes, compare the current shortlist with a vocabulary-wide score and measure where the observed token ranks before and after support. Also measure whether the next mention of a character already present in the call is available.

## Run

Use the ex107 transforms, or build them with `just cc-run` in ../ex107 after building ex106b. Run `just cc-run` here to regenerate the [profiles, metrics and samples](results.json), then `just cc-test`. Use `./repl.py < example.txt` to replay the ten comparisons, or `just cc-chat` and `/mode all`. The default mode is D. Calls longer than 24 words use their last 24. Shorter calls run outside the calibrated setting.

[Poem](POEM.md) · [Solver](solver.py) · [Evaluation](evaluate_solver.py)
