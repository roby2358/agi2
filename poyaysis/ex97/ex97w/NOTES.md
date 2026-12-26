# ex97w · What the water keeps

## Hypothesis before measurement

Hypothesis. KL divergence against a fixed reference will expose distinctions that a commuting but trivial abstraction conceals. Four event slots contain two hearing and two seeing events. Compare keeping all distinctions, merging within senses, merging across senses, and erasing all identity. Expect equal cost in event identity for the two balanced merges but lower loss in sense and vocabulary for within-sense merges. Also measure the two-witness ex97v heads against the intended 95:5 rule. Compute cross-entropy as an attention-weighted sum of surprisal and verify KL independently.

## Finding

Every partition commuted, including the partition that erased every
identity. The right question was which **later decision** survived.
Group the four witnesses by sense and we lose .649 bits about individual
events while preserving all the hearing-versus-seeing probability.
Mix the senses in each group and the same identity cost loses .561 bits
about sense.

### Cross-entropy as a read

Given a positive reference distribution P, compile its attention
weights by inverse softmax as in [ex97u](../ex97u/NOTES.md). Supply
−log₂ Q as the values. The output for each query is the expected
surprisal of Q under P. Because Q varies by query, the audit uses
one value column per query and reads the diagonal. Computing those
surprisals and furnishing the reference are external operations.
Subtract the entropy of P to get KL(P || Q). Against direct relative
entropy the largest error in the four-event panel was below 1e-14 bits.
We clamp numerical negative KL roundoff to zero.

For the two-event [ex97v](../ex97v/NOTES.md) test use the intended
95:5 distribution in the appropriate order. Known names cost essentially
zero. Names outside the map cost .396 bits despite perfect winner
agreement. The rain distractor and uniform attention each cost .714 bits.
This target measures fidelity to the specified confidence, not calibration
against naturally observed choices.

### Removing distinctions

Read four slots in order, *heard*, *hear*, *saw*, *see*, associated
with mother, father, girl and boy. The same compiled head gives odds
19:1 against each alternative, hence matching mass 19/22. Use row
distributions. Let F be hard membership and L a uniform lift within
each class. For reference attention P the coarse read is B = L P F.
Compare the two paths P F and F B by mean row KL. This P is a mixture
of identity and uniform attention, so all tested partitions commute
by construction. To test actual losses, lift back to Q = F B L.
Compare P with Q on the same four events. Then sum both into the same
two sensory classes and compare again. Finally read the verb values
under each distribution, apply ex97u's vote and compare the resulting
4,096-token distributions at the same witness-specific endings.

| Partition | Path KL | Event KL | Sense KL | Vocabulary KL |
|---|---:|---:|---:|---:|
| Keep four | 0 | 0 | 0 | 0 |
| Hearing together, seeing together | 0 | .64873 | 0 | .02039 |
| Pair heard with saw | 0 | .64873 | .56050 | .02091 |
| Pair heard with see | 0 | .64873 | .56050 | .02675 |
| Merge all four | 0 | 1.20923 | .56050 | .03405 |

These are bits per query under uniform query weighting. The initial
vocabulary advantage over the nearer mixed control was only .00052
bits. In a follow-up, the sensory grouping had the lowest vocabulary
KL under all 24 reassignments of the four fixed language prefixes.
These are correlated permutations of one hand-selected set. We supplied
the sense distinction. The experiment does not discover it or establish
that minimizing vocabulary KL leads to better poetry.

Read [What the water keeps](POEM.md) and the [measurements](results.json).
Run `just cc-run`, `just test` and `./repl.py < example.txt`.
