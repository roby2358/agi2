# ex97an · A bell inland

[Poem](POEM.md)

## Question before measurement

Can a single later BPE token help a reader recognize the beginning of the next
line? I expect a supplied plan to help even after removing literal repetition.
Use pairs of continuations in the same held poem. Give each candidate a
turn as the correct answer. Compare the previous line alone, a supplied
future token, and the other candidate's future token.

## Measured result

Across 34 held poems, adding the supplied token to the previous line did
not reliably help. Dropping shared IDs from the previous line reduced
the cue's accuracy. A wrong plan moved the combined score downward.

| Paired choice | Cue | Cue + true plan | Cue + swapped plan | Plan alone |
|---|---:|---:|---:|---:|
| 23,294 choices | 56.88% | 56.68% | 51.47% | 55.61% |
| 23,278 after overlap control | 54.67% | 54.34% | 48.09% | 55.61% |

The mean change with the true plan was −0.20 percentage points
(95% poem bootstrap −5.35 to +4.95). After overlap control it was
−0.33 points (−5.96 to +5.11). Fifteen of 34 poems improved in each test.
The sample is compatible with both useful gains and real losses.

## What we gave the reader

The two candidates are the first four non-special BPE tokens of lines
at least three positions apart in the same poem. Each line has a nonempty
predecessor. Each pair runs both ways with the respective predecessor as
cue. A later token is an oracle hint. We choose the last eligible token
after a gap of at least two tokens. Require a whole single BPE unit using
end markers, at least five construction occurrences and exclusion from
the most frequent 64 non-special IDs. This frequency rule approximates
content. It cannot guarantee it. Both plans must differ and neither may
appear in either cue or candidate opening. The second test also deletes
every token in either candidate opening from each cue, rejecting pairs
if either cue becomes empty.

Use Whitman's unit-normalized topic vectors. Sum and normalize each cue
and candidate. A candidate's attention score is its dot product with
the cue, the plan or their equal-weight sum. Credit a tie within 1e−6
as half. Average choices within poems and weight poems equally. Pairs
reuse the same lines. Bootstrap 5,000 resamples of whole poems with
seed 9709. The two controls share almost all their evidence.

This is a recognition task. The generator must also choose a direction,
express it and maintain it. Even a known destination can repeat what
the cue already tells us. A useful next relation would estimate how a
plan shifts the preference **conditional on** what the cue already
predicts. This test does not rule out richer plans or different weighting.

Run `just cc-test` and `just cc-run` here after building the parent loop.
[Results](results.json)
