# ex97s · What can we build from a missing word?

## Hypothesis before measurement

From normalized Whitman alone, we can recover at least ten recurring
one-slot constructions of four or more words shared across poems.
I expect a word that fills an old slot in a new way in a held poem
to preserve more of the passage's transition structure than a word
of comparable frequency. Test whether the intertwiner criterion adds
anything beyond similarity to established fillers.

Search contiguous spans of 2–12 words within lines and punctuation
boundaries. Keep a frame when at least two poems and two fillers supply
evidence. Count before filtering through the q vocabulary. Compare
against the same words shuffled within each phrase. Use the original
held poems for testing. Hide a word and choose the longest recognized
frame before looking at the answer. For unfamiliar fillers compare with
frequency-matched alternatives. Shuffle the descriptor assignments
within frequency bands as a second control. Check how progressive
removal changes the compatible set. Finally transfer fillers from
other frames, screen out observed passages, and read the first ten
proposals. Report failures. A grammatical slot alone does not establish
agency or a general theory of meaning.

### Fixed measurement choices

Use q's A and B1 single-word rows, normalized separately and joined.
For each established filler x and proposed filler y, take the highest
rank orthogonal projector F identifying them. It removes just the
direction x−y. Score the relative size of F T_x − T_y F for the
two local transition operators. Average over donors. The equality
F x = F y is guaranteed. Agreement on the transitions is not.
Use the same available anchors for all candidates. Include the
unprojected transition difference as a control. Compare the top
choice and pairwise wins among the target and 31 nearby-frequency
content words. Longer frames win ties over shorter, then prefer
balanced gaps and more evidence. Use no held counts for ranking.

The primary retrieval panel uses frames of at least four words, matching
the hypothesis. Shorter frames are counted and can supply fillers. Test
content words with nonzero coordinates in both spaces, excluding exact
anchor echoes and already observed fillers from novel retrieval. Controls
are the nearest 31 by absolute log count, excluding anchors and donors.
For construction, order eligible frames by decreasing width and poem
support, then alphabetically. Pool donors from shorter or equal frames
of at least three words sharing a filler. Rank by projected error. Keep
the first ten distinct frames with a fresh proposal. The novelty screen
uses all poems after scoring and only for the construction display.

## What we found

Whitman reuses thousands of frames. The search can propose new phrases
through those shared slots. **We found no advantage for this particular
intertwiner over simpler ways to rank the proposals.** A frame is a
candidate construction. Many are fragments of the same expression.

Read [the poem](POEM.md) and [the measurements](results.json).
Run `./repl.py < example.txt` for a tour. Use `just cc-run` to rebuild
the local registry and `just test` for the checks. Discovery and scoring
use the original ex97 split. The full registry is regenerable and ignored.
No checkpoint or gradient training was added.

### Discovery

Replace one word at a time with a blank. Preserve word order, internal
apostrophes and the location of the blank. Keep the pattern if at
least two poems use it and at least two different words occupy the
blank. No parse trees or named semantic roles enter discovery.

| Words | Original | Within-phrase shuffle | Usable original |
|---:|---:|---:|---:|
| 2 | 9,453 | 9,992 | 3,348 |
| 3 | 17,866 | 18,470 | 6,778 |
| 4 | 6,618 | 3,018 | 2,789 |
| 5 | 1,154 | 112 | 508 |
| 6 | 178 | 0 | 75 |
| 7 | 28 | 0 | 6 |
| 8 | 7 | 0 | 1 |
| 9 | 1 | 0 | 0 |
| 10–12 | 0 | 0 | 0 |

The shuffle preserves phrase lengths and word inventories. It is one
randomization, so its zeroes are descriptive. Of 7,986 original frames
of four words or more, 3,379 have usable anchors and at least two
content fillers with both q descriptors. This step uses ex97's existing
stop list. Poem counts refer to the frame before filtering fillers.
The 12-word search limit did not determine the longest result.

### The mathematical test

For a passage of word vectors v, form T = Σ vᵢ₊₁ vᵢᵀ. Replace one
filler x by y to get a second passage. With u the unit direction of
x−y, F = I−uuᵀ is a rank-47 projector when the vectors differ.
Identical vectors use I. The ranking cost is

    ||F T_x − T_y F||_F / (||T_x||_F + ||T_y||_F).

The raw control uses I throughout. The comparison uses one space,
but the two operators are passage-specific. This tests local
correspondences within Whitman. We did not discover a single global
self-intertwiner. F is constructed anew for each candidate pair.

A limitation follows directly from the design. F T_x F equals F T_y F
because the projected sequences coincide. The one-sided test measures
what leaks through the discarded direction. Minimizing this leakage
need not select an appropriate word. A strong alternative would infer
F from several examples and freeze it before testing a new pair.

### Recovering an unseen filler

329 of 3,574 eligible held content occurrences had a recognized
four-word or longer frame. Of these, 65 reused a known filler.
The remaining 264 occurrences across 32 poems were the test. A word
can occur elsewhere in construction. Only its use in that frame has
to be new. Most tests (227) involved four-word frames. This is masked
reconstruction with right context available, not next-word generation.

| Ranking | Beats a distractor | First of 32 |
|---|---:|---:|
| Mean cosine to donors | 64.81% | 8.71% |
| Raw transition agreement | 64.46% | 9.85% |
| Projected agreement | 61.51% | 7.58% |
| Projected with shuffled content vectors | 51.22% | 3.03% |

Pairwise ties get half credit. First place requires a strict win.
Shuffling reassigns content vectors in frequency bands of 64.
In 4,000 paired poem bootstrap draws, projection minus shuffled gained
10.29 percentage points (95% interval +5.90 to +15.55). Projection
minus cosine was −3.30 points (−6.18 to +.27). The estimated difference
does not establish a reliable loss or an advantage over cosine.

### Construction and removal

Suppose a boy can occupy “_ at the close of the day” and “of the _”.
Whitman also puts “singing” in the latter. This licenses trying
“singing” in the former. The search ranks such proposals by projected
agreement and checks novelty as a contiguous word string ignoring
punctuation in both splits. It can still reuse most of a line. The
source shown by the REPL is the first available bridge, not necessarily
the only one.

| First ten transfers in order | My reading |
|---|---|
| is the strength of a man or woman | Plausible predicate awaiting a subject. |
| singing at the close of the day | A coherent image with an action and a time. |
| celebrate in the midst of the crowd | A coherent invitation. |
| i swear i begin to see savage | An adjective stranded without its noun. |
| is the dull of a man or | Broken both at the slot and at the edge. |
| the busy in the midst of the | An incomplete grouping. |
| the dull of a man or woman | Same doubtful substitution as number five. |
| all the measure of the world | A plausible poetic noun phrase. |
| in the midst of the limbs | Grammatical but leaves the image ambiguous. |
| of the buffalo of the earth | A strained chain of modifiers. |

Follow-up check. The bridge rule admitted 81.44% of the true unseen
fillers and 66.40% of distractors. Ranking above used all 32 candidates
independently of this check. The pool often runs to thousands of words.
A shared filler alone is a permissive license.

The longest frame had no alternative at that length and slot, even
after erasing all anchors. As a second check we chose the frame found
in the most construction poems (109). Erase the filler and then the
nearest anchors, breaking ties to the left. Count the union of observed
fillers at the original slot among matching usable four-word frames.

| Visible pattern | Compatible frames | Fillers |
|---|---:|---:|
| the _ of the | 1 | 255 |
| _ _ of the | 36 | 326 |
| _ _ _ the | 158 | 638 |
| _ _ _ _ | 623 | 1,154 |

The set must grow or stay fixed under erasure. The interesting result
is how little the complete frame resolves. “Pulse”, “law”, “weeds”
and “scream” all remain available. The next question is whether a
second relationship elsewhere in the passage can narrow the same slot
while preserving the image.
