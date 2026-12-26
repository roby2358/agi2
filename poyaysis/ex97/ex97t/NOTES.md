# ex97t · Who heard the birds?

## Before measurement

Hypothesis. An explicit record of the action following a participant
can carry a distinction that gets lost in ordinary next-token scoring.
If the compiled topic descriptors encode the relevant senses, adding
the recalled verb's cosine to vocabulary logits should improve the
preference for sound after hearing and sight after seeing. A fixed
dictionary of verb-to-noun links is a separate positive control.
Neither all-or-nothing accuracy nor a preferred word alone establishes
that the model connected the right participant with the right action.

Anna, Jo, later and remembered are outside the 4,096-token D vocabulary.
Use definite descriptions and “years after, the mother would remember
the …”. Change one assignment while keeping exactly the same tokens
in the paired histories. Ask about both participants and reverse clause
order. Include a second set of participants with “could hear” and
“could see”. Score both the immediate word and the whole continuation.
Test hearing versus touch on rain as a transfer check. A separate
ambiguous case gives the same person both experiences.

Compare the common ending alone, native D, a lookup of the immediate
successor of the participant, supplied action records, a simple parser
reading the text, and swapped records. Give every descriptor vote
strength two. The dictionary control adds two natural log units to the
corresponding word. Both interventions act at the gap only. No update
to D. For the primary measure take the change in log odds of the first
alternative over the second when the queried person's action changes
from second to first. Require the correct winner under both assignments
for a strict reversal. Compare the same endings with an intervening
line and beyond the 128-token window. Sample freely to check whether
the preference actually surfaces in verse.

## Follow-up planned after the first run

One matched draw went from “songs” to “clouds”. Test whether that
generalizes beyond these two words and the original alternatives.
Compare voice, music, song, echo and whisper with shape, color, light,
face and sky. These handpicked lists are exploratory, with no claim of
independence from the initial draws. Sum probabilities over each list.
Also calculate the full-distribution change between the two assignments.
Check the original and reversed record separately and compare a single
next-token draw coupled by shared Gumbel noise across 512 draws per assignment
on the original mother prompt. Keep these distinct from the original
eight 32-token continuations.

## What happened

The original Whitman barely responded to who did what. A small external
record connected the queried person to a verb. Whitman's own topic
vectors then changed the odds in the expected direction. **We supplied
the binding rule.** The model supplied the associations. Scoring a whole
phrase exposed how quickly the two can come apart.

Read [Two accounts](POEM.md), [measurements](results.json) and [48
draws](samples.json). Run `just cc-run`, `just test` and
`./repl.py < example.txt`. The REPL starts with the mother and father.
Use `/sample 2` for the two matched continuations discussed below.

### The minimum intervention

> the mother heard the birds. the father saw the birds. years after, the mother would remember the …

Exchange “heard” and “saw”. The following numbers are odds of *sound*
over *sight*. Above one favors *sound*. The phrase comparison includes
*of the wings* on both sides.

| Method | Heard | Saw | Heard, phrase | Saw, phrase |
|---|---:|---:|---:|---:|
| Ending alone | .922 | .922 | .616 | .616 |
| Native D | .976 | .974 | .623 | .622 |
| Parsed record + topic vote | 1.418 | .963 | .905 | .614 |
| Swap the record | .964 | 1.416 | .615 | .904 |
| Parsed record + dictionary | 7.208 | .132 | 4.600 | .084 |

The descriptor vote flips the word choice. It still favors *sight of
the wings* in both stories. Even the winning word *sound* receives
only .174% of the whole distribution in the first story.

### What the controls do

Each condition has six participant pairs × two clause orders × two
queried participants. Each comparison uses both assignments. These are
24 related probes per condition, with only a few verb contrasts. They
are not independent replications of semantic learning. We checked
identical token multisets. All six pairs and all three constructions
were evaluated without fitting parameters to any of the examples.

The parser reads the normalized words in “the X [could] V the Y”.
It stores X → V and retrieves the set for the named witness. It does
not represent Y, resolve pronouns or discover the grammar. The supplied
and parsed records agree on these templates. The successor control reads
the next word after X. It works just as well for *heard* and *saw*,
but retrieves *could* for both *could hear* and *could see*.

At the gap multiply each native probability by exp(2 × cosine) and
renormalize, using the verb and candidate's 24 topic dimensions from
ex97a D. This operates on the final mixture. It requires no hand-picked
answer words. The separate dictionary control awards +2 to the intended
answer by construction. All later tokens use the native model. A full
phrase score includes the native conditional probability of each
subsequent token given the candidate and the appropriate history.

| Immediate scene | Native log odds shift | Successor shift | Parsed shift | Native reversals | Parsed reversals | Parsed phrase reversals |
|---|---:|---:|---:|---:|---:|---:|
| heard / saw birds | .00009 | .386 | .386 | 0 | 18 | 2 |
| could hear / could see birds | −.00005 | −.00005 | .411 | 3 | 24 | 0 |
| heard / felt rain | .00062 | .903 | .903 | 0 | 24 | 0 |

Shifts use natural logs. Positive means the first action moved the odds
toward *sound* relative to *sight* or *touch*. The dictionary produced
24 strict reversals in every immediate word and phrase test. Swapping
records reversed the direction of the average shift. The shifts added
by each fixed verb pair are algebraically constant across witnesses.
The 24 contexts change the base odds against which that shift competes.

An extra nine tokens left 17 of 24 strict word reversals for the birds.
After 162 intervening tokens all native histories for a given question
were identical inside the 128-token window. The parser could still read
the full text outside that window. It retained a .386 shift but gave
zero word reversals and 24 phrase reversals. The repeated intervening
line changed the baseline enough to move both tests across different
thresholds. This shows the sensitivity of winner counts to the exact
ending. It supplies no evidence for internal long-term memory.

When the same person both heard and saw, the parser kept both verbs.
Averaging their votes moved log odds from .026 to .207. Keeping both
readings available does not guarantee equal support.

### Does the distinction surface in free writing?

At seed 972201 the two assignments yielded “songs of space” and
“clouds cause by”. The later lines converged on the same disjointed
text. The first word differed in one of eight paired descriptor draws.
The native and dictionary arms each kept the same opening word in all
eight. The apparent aptness of this particular change prompted a
broader diagnostic.

For the ten exploratory image words listed above, the parsed shift
in log odds of auditory over visual alternatives averaged +1.282
versus −.00011 native. Swapping the record gave −1.282. The dictionary
left those relative odds intact because neither designated answer
belongs to the lists. The categories are subjective and the test
reuses the same verb pair.

| Readout | Mean total variation across 24 swaps | Changed next tokens in 512 paired draws |
|---|---:|---:|
| Native | .00075 | 1 |
| Parsed + topic vote | .16887 | 119 |
| Parsed + dictionary | .00702 | 10 |

The last column uses just the mother prompt and a single RNG stream
(seed 972300) with shared Gumbel noise within each pair. A change need
not be appropriate. The narrow dictionary excels at the two-choice
test while scarcely changing free generation. The descriptor vote
moves much more of the vocabulary. The next test is to preserve the
relationship through the phrase and retire it when the subject changes.
