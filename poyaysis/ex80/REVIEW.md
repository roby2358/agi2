# Review of ex80

Claude Opus 5.6, 2026-12-25. I read the ex80 notes closely and ex81–84,
HYPOTHESES.md and ROADMAP.md more quickly. All 49 tests pass, including three
for the new check described below. I haven't rerun the experiments.

## In short

Ex80 takes a small trained poetry model apart and tests nearly every
tempting story about it against a control. That discipline is the best
thing about the project. We can now **reproduce** much of what Daughter
does with tables. We can't yet **explain** it in rules a person could
read and use. The next step should close that gap. More agreement won't.

## What holds up

**The pointer does the copying from memory.** In `A B … C D … A`,
Daughter prefers B 88.87% of the time. Cut the "character before" half
of the key from the four attention heads and the figure stays at 89.60%.
Cut it from the pointer alone and it falls to 59.13%, near the chance
level of 50%. This is the cleanest result in ex80. It names a part,
its job, and a cut that shows the part is doing that job.

**A close copy can miss the behavior.** Hand-built copy rules reached
84.12% agreement in combined mode. They also preferred the earlier
successor 98.63% of the time, against Daughter's 88.87%, and made it the
top choice 9.57% of the time against 2.10%. Daughter has learned when
*not* to copy. The agreement score alone would have hidden that.

**The null results are worth keeping.** Opposing images showed little
sign of making the heads interact more. The "I love you → you love me"
rule failed on "he loves her." Unit 33 responds to clause openings, yet
removing it barely changed where the pointer looked. Each result stopped
a good story from becoming a wrong belief.

## Legible? Not yet

It is tempting to say we've made Daughter legible. Some pieces look that
way. A second-layer head groups 春夏秋冬, the four seasons. Another
grouping collects the pronouns. I don't think we have gotten there, for
four reasons.

1. **The tables work, but nobody can read them.** The corrected first layer
   stores 33,748 numbers. That is 4.9% of the full tables and still far
   more than anyone can read. The repair forests have over 130,000 nodes.
2. **We notice the groups that make sense.** The same
   methods also return groups like 亮搬盞把火幸, with no clear meaning. A few readable groups among
   many are what we would remember either way.
3. **Some of the meaning was supplied.** Daughter starts with a fixed
   list of 128 numbers for each character, its descriptor. Compare those
   lists alone and the closest characters to 春 (spring) are 夏冬秋, the
   other three seasons. The closest to 我 (I) are 你妳他們她. A group we
   "discover" may be one the agents put in. The next section says more.
4. **A label hasn't earned a prediction.** Calling a group "seasons"
   doesn't yet tell us what Daughter will do next in a poem we haven't
   seen.

I suggest a stricter meaning. **A part of the model is legible when
someone can read our description of it, predict what the model will do in
a new case, and beat a reader holding a false description.**

## What was built in, and what was learned?

Rob's hypothesis is that the agents coded the first layer to handle
induction, structure and meaning, then used 400 training steps to build
the second layer's lookup tables. I think it is half right. Some of the
work was built in. The line doesn't fall between the two layers.

**Built in.** The [sampler page](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html)
counts 491,520 of the 638,976 numbers as trainable. The other 147,456
exactly match the combined size of three pieces. That they were the
frozen ones is my inference.

| Piece | Numbers | What it supplies |
|---|---:|---|
| Descriptors | 49,152 | Meaning. Related characters start out close together. |
| Position tables | 49,152 | Distance. Each head's score falls by a fixed amount times ln(1 + \|d − 1\|), where d is how many characters back it looks. The amount is 2.5 for the local head, 0.7 for the broad head and 0.45 for the pointer. |
| Output bias | 49,152 | Frequency. One score per character, the same at every position. It appears to be the log of how common the character is. |

Both layers use the same two distance formulas. The "character before"
half of the key is also part of the design. It is in both layers and in
the pointer. The pointer comes after the second layer, and it does most
of the induction.

**Learned.** Both layers have the same design. Their learned weights
look alike too: plain bell curves, with no sign of hand-coding in the
first layer. I then made the heads in one layer look by distance alone,
by zeroing their queries.

| Change, on the 192 poems used below | Agreement |
|---|---:|
| First-layer heads look by distance alone | 87.43% |
| Second-layer heads look by distance alone | 88.08% |
| Pointer looks by distance alone | 78.93% |

What the two layers learned about where to look matters about equally.
So I'd put it this way. **The agents built in meaning, distance,
frequency and a copying tool. Training taught both layers and the
pointer to use them.** The lookup tables are our description of what was
learned, and they describe the first layer as well as the second.

I haven't seen the training code, so a special starting point for the
first layer remains possible. A step-0 checkpoint would settle it.
[OpenAI's report](https://openai.com/index/surprising-agent-behavior-in-eim1/)
says the wedding game had five "ages" of one model from the same run. The
sampler has only step 400. These were one-off checks and their script
isn't in the repo.

## How much is left to explain?

Agreement needs a floor. I built a table from the 768 ex80 fit sequences.
It averages Daughter's own predictions after each character, then after
each pair of characters. It knows nothing about the rest of the passage.

| Agreement with Daughter's top choice | Poems | Balanced |
|---|---:|---:|
| Always guess 。 | 24.70% | 54.52% |
| Last character | 55.40% | 61.00% |
| **Last two characters** | **66.19%** | **61.43%** |
| Daughter with both second-layer heads removed | 82.39% | 77.25% |
| Daughter with both first-layer heads removed | 70.01% | 70.05% |

Two things follow.

* **The last two characters settle two thirds of the poem positions.**
  The repaired hard-selection program scored 76.22% on a different
  sample, about ten points above this floor. The interesting behavior
  lives in the remaining third. Score those positions separately.
* **The balanced stream has a high floor.** Faced with shuffled text,
  Daughter's favorite next character is a full stop 54.52% of the time.
  Always guessing 。 matches it there. Report the floor beside every
  balanced score.

Setup: 192 poems of 64 characters (seeds 8900 and 8901) and 48 shuffled
sequences from ex79's `balanced` (seed 8902). Counts were smoothed with
four pseudo-observations for one character and two for pairs. Pairs not seen
in the fit data fall back to one character. On the balanced stream that
is 96% of them. The head removals zero the output matrices and leave the
feed-forward layers and pointer in place. The approximate 95% interval
for two characters on poems is 64.64–67.73%, over sequences. Run
`just cc-floor` to regenerate floor.json. See [floor.py](floor.py).

## Where I'd be careful

**"Keys tolerate categories, values don't" needs one more control.**
Grouping keys cost 0.70 points (72.61% to 71.91%). Grouping values cost
5.97. That looks like finding by category and delivering the particular,
and I like the idea. But *randomly relabeled* key groups still scored
70.07%. Much of the tolerance may mean that these keys matter less, with
about 1.8 points left for the meaning of the groups. The value groups
have no matching random control. Run it before building on this.

**Daughter grades its own poems.** The test poems are sampled from
Daughter. That is right for measuring imitation. It says little about
how the model reads a poem written by a person.

**There is one checkpoint.** We can say where copying happens in this
model. We can't say when it appeared in training, or whether another run
would put it in the same place.

**Many comparisons, few held back.** The notes say so honestly. Before
the next round, write down one main measure and the result that would
change our minds.

## Direction

Move from **matching** Daughter to **predicting** Daughter. A smaller
rule set that a reader can use is worth more than another point of
agreement. The project's larger question is whether a machine can apply
an abstraction and still keep hold of the particular, like who lent the
kite to whom. Daughter's pointer is a small working example of keeping
the particular. That makes it the part to understand first.

## Experiments, in the order I'd run them

### 1. The rulebook test

*Can anyone use our explanation?*

Write at most 50 plain rules for Daughter on one page. For example: "If
the last character appeared earlier, favor what followed it, unless…"
Give a reader the page and new passages. Ask which of two characters
Daughter ranks higher. Include edited passages, where one character
changes and the reader must say which way the preference moves.

Use only positions where the two-character table is wrong. Compare three
pages: our rules, the same rules with their group labels shuffled, and
the table's most common entries. Use at least one person who reads
Chinese. A language model can be a second reader if it sees only the page.

**Success:** our page beats both others on unseen passages.
**Failure:** the shuffled page does as well. Then our labels are
decoration and we should say so.

### 2. The missing control for keys and values

*Is it the category, or just the key?*

Repeat the grouping test with random groups of the same sizes, for keys
and for values, over at least 20 draws. Report the cost of each on the
hard positions. This is cheap and decides whether a favorite idea stands.

### 3. Which groups were supplied?

*Did Daughter learn the seasons, or was she given them?*

HYPOTHESES.md already suggests shuffling the descriptors. I'd do it soon,
because every claim about discovered meaning depends on the answer. Start
with a check that needs no training. Group the characters by descriptor
alone and measure the overlap with the groups found in each head. The
interesting groups are the ones the descriptors don't predict.

Then train twins with real descriptors, with descriptors shuffled among
the characters, and with none. Use at least three seeds of each.

**If the seasons group returns without descriptors,** Daughter can learn
it from the poems. **If it disappears,** it was mostly a gift, and we
should stop counting it as a discovery.

### 4. When does Daughter decline to copy?

*What does it know that our rules don't?*

The notes already ask for this, and I'd put it high. Take positions where
the cue repeats and the simple rule says copy. Separate those where the
pointer follows from those where it holds back. Try readable causes
first: distance, a clause about to end, a character copied recently,
a strong ordinary continuation. Change one at a time in matched pairs.
Go to directions in the hidden state only if these fail. Any answer goes
straight into the rulebook.

### 5. Does a pointer free the heads for other work?

*Hypothesis 15, with one addition.*

HYPOTHESES.md already proposes four models: ordinary or shifted keys,
each with or without a pointer. I'd add a prediction about **where**
the copying goes. If a built-in tool satisfies the need, training has
little reason to build another.

| Model | If the idea is right |
|---|---|
| Shifted keys, pointer | The pointer copies. Cutting the heads' shifted keys changes little, as in Daughter. |
| Shifted keys, no pointer | One layer of heads learns to copy. Cutting their shifted keys breaks it. |
| Ordinary keys, pointer | Copying needs the first layer to pass along the previous character. Cutting that path breaks it. |
| Ordinary keys, no pointer | The two layers split the job. Breaking either one breaks it. |

Then ask what the freed heads do. Compare how much the second-layer heads
add beyond the two-character table, leaving out repeated cues. **If the
pointer models gain nothing there, the pointer adds copying and frees
nothing.** Train at least three seeds of each and match the parameter
counts as closely as the designs allow.

The training text matters for this experiment and for the descriptor
twins. Daughter learned from 163 KB of the agents' own writing. OpenAI
reconstructed it as 1,689 passages. I haven't found that set published.
Poems sampled from Daughter are easy to get, but they carry its habits,
including its copying. Use them for a trial run. Use text that Daughter
didn't write for the result.

### 6. From the last character to the role

*Can the pointer look for who, instead of what came before?*

This connects ex80 to hypotheses 5 and 14. Daughter finds an item by its
neighbor. Give a small model a pointer that finds an item by the role it
played, with correct roles supplied at first. Compare "Tim lent Jo the
kite" with "Tim borrowed the kite from Jo." The names stay in the same
order, but the kite ends up with Jo in one and with Tim in the other. If supplied roles don't help, there is no
point trying to discover them yet.

## Housekeeping

* **NOTES.md needs a front door.** It is 1,741 lines with 28
  top-level sections, newest first in most places. A short list at the top would help: the
  question, the answer in one sentence, and a link.
* **`just cc-all` stops at `cc-revise`.** The later studies aren't part
  of it. Add them or rename it.
* **Some recipes need files the justfile doesn't mention.** `cc-pointer`
  and `cc-combined` list only `cc-trace`. They also read output from
  `cc-data` and `cc-discover`, and NOTES.md names `cc-fields` as well.
* **`../ex76/daughter.py` leaves config.json open** at line 29. It
  causes the only warning I saw in the test run.
