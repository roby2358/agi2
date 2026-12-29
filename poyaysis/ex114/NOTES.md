# ex114 · Does the forecast belong to this passage?

## Hypothesis before measurement

The forecast in ex113 may buy high evaluator similarity by favoring
globally convenient words. Pair a prediction with a different poem's
future. A passage-specific improvement over fluency should be larger
on the real continuation. Use the independent vocabulary geometry
and the same positions as ex113. Compare with the passive topic as
well. Continue with one question at a time. Treat all follow-ups
as exploratory.

## Finding

Almost all the original score gain followed the generator into the
wrong poem. The expected future similarity rose 0.05904 against the
right passage and 0.05619 against an unrelated one. Their difference
was 0.00285 [−0.00314, 0.00931]. With same-poem shuffled lines the
difference was −0.00113. A low regret value alone gave us little
evidence that the generator was heading somewhere specific.

The most useful rule so far takes a four-line topic, subtracts a
typical topic, then makes a small adjustment to local fluency. It
improved the probability of the actual word by 0.0740 bits on average
in Whitman and 0.0622 in Melville. It did not demonstrate a coherent
plan. In particular, the Melville interval for our independent
passage-specific measure included zero.

## Sequential studies

| Study | Decision |
|---|---|
| [a](ex114a/NOTES.md) | Remove the common forecast direction. |
| [b](ex114b/NOTES.md) | Test a direct future-minus-past target. |
| [c](ex114c/NOTES.md) | Remove lexical echoes from future evidence. |
| [d](ex114d/NOTES.md) | Apply the same removal to control passages. |
| [e](ex114e/NOTES.md) | Preserve the probability assigned to visible words. |
| [f](ex114f/NOTES.md) | Reduce the adjustment budget. |
| [g](ex114g/NOTES.md) | Center the passive baseline too. |
| [h](ex114h/NOTES.md) | Change the duration of the topic estimate. |
| [i](ex114i/NOTES.md) | Substitute a different passage's direction. |
| [j](ex114j/NOTES.md) | Transfer both rules unchanged to Moby-Dick. |

## Replay and measurement

Run `just run`, `just check` and `just chat < example.txt`.
[Driver](explore.py) · [Probes](probes.py) · [First results](results.json)
· [Poem](POEM.md). The REPL requires two words after the question
mark and suggests possible third words. Short histories use zero
padding. It never reads the target word.

Use the [ex113 protocol](../ex113/NOTES.md) and independent evaluator.
Only the third word changes. The earlier lines and following probes
are observed text. Intervals are exploratory 95% group bootstraps,
without adjustment for the successive choices. All models score the
same 701 words. For a proposed word distribution q and reference p,
the expected change in word vector is (q − p) times the independent
embedding. Dot this change with the mean of the five future line
directions. Subtract the analogous score against a comparison passage.
This difference asks whether a change helps more in the right place.
A positive dot product can coexist with bad generated language.

From d onward the local control draws five distinct lines from the
same poem after excluding the previous 16, current line and five
target offsets. Removing prompt words from both sides would otherwise
empty control lines inside the prefix. We compare with another group
separately. Both controls are retrospective evaluation tools only.

In each results.json a triple gives group mean and interval. Positive
bits means less surprisal for the observed word. Top1 is change in hit
fraction. Gain is the local contrast. KL is in nats from the named
comparator, which may itself be tilted. Budget constraints are always
relative to unmodified fluency. The word vectors and policy directions
are supplied measurements of association. Nothing here establishes
authorial intent or causal influence.
