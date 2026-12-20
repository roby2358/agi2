# ex62 · Can predictive utility help us choose better intertwiners?

## What we want to show

Can we choose twelve attention heads that predict unseen continuations
more accurately by asking what each abstraction adds to the others?

We already ask whether an F preserves observed relations and how often
it recurs. We want to add a third question. **Once we know the prefix
through the heads we already have, what does this F tell us about the
next token?**

**Incremental selection improved next-token prediction.** Across 104,011 fresh positions, choosing heads for what they added to the current set gave 337 more correct first guesses than choosing by recurrence.

## A working example

> The little girl opened the door.
>
> The little boy opened the box.
>
> The old man opened the window.

Suppose one F captures a recurring pattern of determiner, adjective and
noun. Another connects an agent, an action and the object of that action.
Which would we keep if we had only one head left?

> The little girl opened the ___

The second F might narrow the continuation to things that can be opened.
But if another head already supplies that information, the first F might
add more. The answer depends on the other heads and on what we ask them
to predict.

These are hypothetical interpretations. Discovery sees opaque BPE token
IDs. The next token may be only part of a word. Inspect the decoded
passages after selection to see what the chosen heads actually capture.

## Why try this now?

[ex59](../ex59/NOTES.md) used directional transitions at lags one and two.
It measured how well each projector commuted with operators built from
a complete passage. Several popular heads captured similar story openings.

[ex60](../ex60/NOTES.md) found substantially more recurring clusters after
attention. Giving those discoveries a stronger influence in the feed-forward
layer produced little predictive benefit. Here we change which abstractions
get into the model in the first place. Keep the decoder and head budget
fixed so we can measure the effect of selection.

## Two meanings of prediction

### Can we advance an abstract state?

Let T advance a concrete state, F map it to an abstraction, and S advance
the abstract state. The two paths agree when

```text
                 T
       x ───────────────→ T x
       │                   │
     F │                   │ F
       ↓         S         ↓
      F x ──────────────→ F T x

                F T = S F
```

[ex57](../ex57/NOTES.md) illustrates the distinction between predicting
a role and identifying an individual. We could identify the protocol
role without knowing which protocol a physician would issue.

For language, many continuations can follow the same prefix. Treat the
observed successor as one sample. For a concrete diagnostic, let x_t be
the mean token vector in the causal window ending at t. For a projector
F = U Uᵀ, use z_t = Uᵀ x_t as its abstract coordinates. Fit a small linear
S on training pairs to predict z_(t+1) from z_t. Freeze S and measure
squared error on unseen pairs against persistence and a training-mean
predictor. Report target variance and flag constant projections.

Adjacent windows share most of their tokens. Beating persistence matters.
This diagnostic measures approximate abstract prediction on observations.
It cannot establish an exact operator identity from text alone.

### Can we predict the next token?

Let X be the prefix, Y the next token and Z_i the output of the causal
attention head compiled from F_i. In information-theoretic terms, the
uncertainty removed by one head is

```text
U(F_i) = H(Y) − H(Y | Z_i) = I(Y; Z_i).
```

For an existing set of heads A, the additional information is

```text
U(F_i | A) = H(Y | Z_A) − H(Y | Z_A, Z_i)
           = I(Y; Z_i | Z_A).
```

A head can predict its own abstract successor well while discarding
distinctions needed to identify Y. Record the two outcomes separately.
Next-token prediction is the primary test for choosing heads.

## First CPU experiment

1. Reuse the frozen ex59 tokenizer and embedding from the 5,000-story
   corpus. Use its first 500 stories for candidate discovery, with the
   same four 16-token windows and two lag searches per story. This keeps
   the dense comparison small enough to rerun.
2. Reuse ex59's energy checks, relative commutator error and complete-link
   clustering at cosine 0.90. Count distinct supporting stories and windows.
   For the first comparison use rank-one representatives supported by at
   least two stories. This gives every head one scalar feature. Record
   how many candidates survive. Report a shortfall if fewer than twelve
   distinct representatives qualify.
3. Use the remaining 4,500 stories for fitting candidate readouts. Reserve
   two fresh, disjoint sets of stories outside the 5,000 for selection and
   final evaluation. Start with 100 selection stories and 500 test stories.
   Exclude the stories already used for ex60 validation and confirmation.
   Deduplicate by full text and save the source row IDs and seeds.
4. Compile every eligible F into the same causal head used in ex59. Cache
   its output for each prefix. Reset at story boundaries. At position t
   the head may see only tokens through t. Change the suffix and check
   that the feature stays fixed.
5. Fit the same ridge readout for every comparison, with penalty 1 and
   an unpenalized intercept. The empty set predicts training token
   frequencies. Score each set on the selection stories by mean squared
   distance from the one-hot next-token target.

```text
gain(i | A) = loss(A) − loss(A plus i)
```

Positive gain means the extra head helped this decoder on unseen prefixes.
A negative value is possible. This practical score measures decoder
performance. It is not an estimate in bits of conditional mutual information.
Use feature and target cross-products to avoid storing a vocabulary-sized
prediction vector for every candidate at every position.

## Select twelve heads

Keep three fields visible in the registry. Fidelity is the relative
commutator error, where lower is better. Recurrence counts distinct
stories and passages. Predictive utility records both standalone gain
and the gain at the step where a head joins the set.

| Selection rule | Question |
|---|---|
| Recurrence, with fidelity breaking ties | How far does structural support get us? |
| Standalone gain | Do the twelve best individual predictors work well together? |
| Incremental gain | Does rescoring after each choice reduce redundancy? |
| Seeded random eligible sets | How much does selection matter within this pool? |

Use the same eligibility and distinctness rules for every row. Skip any
candidate whose projector cosine with a selected head reaches 0.90.
Break gain ties by support, then lower error, then stable candidate ID.
For incremental selection start empty, take the largest gain, refit and
rescore the remaining candidates. Record the first step where no positive
gain remains. Continue to twelve for the fixed-budget comparison and
retain the shorter result separately. Greedy selection can miss pairs
that help only when taken together.

## What would count as evidence?

Freeze all selections before opening the test set. Compare squared loss,
top-1 and top-5 accuracy on identical next-token positions. Report paired
uncertainty intervals by resampling whole stories. Plot the gain at each
step, record runtime and peak RAM, and inspect prefixes where the winning
token changed. Include examples where a prediction got worse.

If incremental selection beats recurrence on fresh stories, we have
evidence for including prediction in the registry. If it also beats
standalone selection, we have evidence that the other heads matter when
scoring a new F. If the advantage disappears on fresh stories, record
how much of the apparent gain came from searching the selection set.

## Results

We found 4,000 candidates in 2,000 passages. Of 1,958 clusters, 75
spanned multiple stories. All 75 representatives had rank one. The
frozen tokenizer and embedding came from 5,000 stories, which explains
why this 500-story search differs from ex61's 500-story embedding.

We used 500 stories for discovery, 4,500 for fitting, 100 for selection
and 500 for testing. [Source IDs](splits.json) follow ex59 seed 59 and
skip all 600 ex60 evaluation stories. The test set contained 104,011
next-token positions. We checked all nine saved readouts against those
positions and reproduced the paired intervals.

| Selection | Squared loss ↓ | Top 1 | Top 5 |
|---|---:|---:|---:|
| Training frequencies | 0.988286 | 6.491% | 19.616% |
| Random mean, seeds 620–624 | 0.979406 | 8.401% | 23.174% |
| Recurrence and fidelity | 0.979445 | 8.543% | 22.985% |
| Standalone prediction | 0.978899 | 8.585% | **24.219%** |
| Incremental prediction | **0.976486** | **8.867%** | 23.997% |

These readouts see only the selected scalar heads and an intercept.
Ex60's residual readout also sees the current token. Its higher accuracy
answers a different question.

Incremental selection beat every random draw on loss and top 1. Against
structural selection its top-1 advantage was 0.324 percentage points
(95% paired story bootstrap interval +0.190 to +0.462). Its loss fell by
0.002958 (reduction interval 0.002769 to 0.003148). Against standalone
selection it gained 294 correct first guesses but lost 230 top-five hits.
The latter difference was −0.221 points (−0.390 to −0.048). We used
2,000 resamples with seed 620. These intervals describe variation across
test stories for these fixed models.

Only five of the twelve standalone heads also made the incremental set.
Every incremental step improved selection loss. The last head selected
was the most recurrent one. Its value depended on which other heads
were already present.

![Loss reduction at each of twelve steps](gain.svg)

Incremental selection corrected 2,625 structural predictions and spoiled
2,288. After “the village was safe and happy” it correctly switched a
comma to a period. After “Once upon a” it replaced the correct “ time”
with “ a”. The net improvement leaves many familiar phrases vulnerable.

## Reproduction

Run `../../.venv/bin/python run.py`, then `../../.venv/bin/python verify.py`.
The recorded run took 19.65 s and peaked at 1,021 MiB. Use `python3 plot.py`
to regenerate the figure. [Results](results.json) include the candidate
registry, zero-based pool indices, gains, paired intervals and examples.
Run `./repl.py < example.txt` or use `/model structural` and
`/model incremental` interactively with the same prompt.

## Output repetition check across experiments

The REPLs use a 4× penalty per occurrence in the last 24 IDs and an extra
factor for completing a previously seen pair. Cap the exponent at six.
Divide positive scores and multiply negative scores so both move down.
Use `/penalty 1` to recover raw greedy output. All training, model selection,
held-out scores and archived raw reference generations stay unchanged.

[repetition.py](repetition.py) counts repeated overlapping trigrams
inside 24 generated IDs for each of the three ex60 prompts. The total
fell from 114 to zero over twelve continuations. The raw counts were
27 for ex59, 39 for ex60 D, 9 for ex62 incremental and 39 for ex63
damped depth four. This is a small decoding check. It measures loops,
not prose quality. See [the individual counts](repetition.json).
