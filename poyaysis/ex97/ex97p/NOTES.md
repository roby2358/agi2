# ex97p · What the wire brought up

## Before measurement

Hypothesis. On the remaining 19 poems the single-pass fourfold rule saves bits on fresh words over future, shuffled cues and only the last four tokens. Independently test for higher late prompt margin versus future with eight new seeds per opening. Freeze both tests before opening the panel. Cluster intervals by poem or opening.

## Observation

On 164 fresh targets in 18 eligible poems the gain over future was .0018 bits (95% paired poem bootstrap −.098 to +.119). It beat shuffled by .207 and recent by .153. A poor steering rule can hurt. Beating one does not establish an improvement over the base model. Across all 367 targets the gain over future was −.00012 bits.

The late descriptor margin rose by .00732 (95% prompt bootstrap .00109 to .01357) across 64 draws. We added the paired interval after computing the means. The eight openings are reused with new seeds. This is evidence of a small topical shift on those prompts. The descriptor comes from the same corpus, the foil prompts can share words, and token novelty does not exclude word overlap in phrases. No human judgments of coherence follow from this score.

Use `just repl` or pipe example.txt to ./repl.py. /solve shows the eight most probable content candidates after steering. Strength is fixed at four. Free generation uses the last 24 tokens for semantic evidence and up to 128 for the underlying transformer.

Run `just cc-run` here after `just cc-catalog` in ex97. See [measurements](results.json) and [poem](POEM.md).
