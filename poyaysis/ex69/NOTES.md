# ex69 · Language as winnowing

## What we want to show

Can a model read a sentence by eliminating possibilities, then predict
the next word by counting what survives? Can it do that for two animals
it has never seen together?

> The quick brown fox jumped over the lazy dog. Moments later the animal above was the …

The answer is **fox** in this little language. Change *jumped over* to
*ducked under* and the answer becomes **dog**. Hide both motion words
and both animals are equally possible. The fox and dog never appear
together in training, in either order.

## What a possibility is

Here a possibility is a complete two-sentence text. The first sentence
describes a scene. The second names either participant by its relative
position. We stipulate that the spatial relation persists until the
second sentence. The model represents no other facts about the scene.
It cannot tell whether the lazy dog is asleep.

We assign one bit to each possible text and compile a mask for each
word at each position. For prefix state S and mask M, the update and
next-word distribution are

$$
S_{i+1} = S_i \cap M_{i,w}, \qquad
P(w\mid S_i) = \frac{|S_i \cap M_{i,w}|}{|S_i|}.
$$

This assumes a uniform prior over texts. At each position the masks
partition the universe. An empty state signals a contradiction and
provides no distribution. Every update is a projection on indicator
vectors. The projections commute when we retain the position labels.
Word order matters because changing positions changes the masks.

| Input through | Texts left |
|---|---:|
| Start or The | 6,048 |
| quick | 2,016 |
| brown | 672 |
| fox | 84 |
| jumped | 42 |
| over the | 42 |
| lazy | 14 |
| dog. | 2 |
| Moments later the animal | 2 |
| above | 1 |

The two possibilities after *dog* describe the same event. They differ
in what the speaker will say about it. Even this small model distinguishes
uncertainty about the scene from uncertainty about the continuation.

## What we supplied and what the model learned

We supplied a fixed 19-token template including two periods, eight animal
names, three choices for each of three adjective positions, two paired
motions and two spatial queries. Animals must differ. We held out four
unordered pairs in both directions for every modifier, motion and query.
That leaves 5,184 training texts and 864 test texts.

We supplied the answer position and the hypothesis that it copies an
earlier word. The learner tries increasing subsets of earlier positions
as cues. Within each group of training texts with identical cues, it
requires a unique earlier non-cue position matching every answer and
at least two distinct answer values. It retains all minimum-size solutions.

Two cue pairs worked. Both selected the first animal for *jumped above*
or *ducked below* and the second for the opposite combinations. The
second rule uses *over* and *under* in place of the verbs. The corpus
cannot distinguish these explanations because the words always co-occur.

The compiler uses the first rule and recombines training vocabulary in
the supplied slots, keeping observed motion pairs together. It constructs
all 6,048 texts including unseen animal combinations before testing.
The test labels come from a separate generator. Both learned rules matched
every held-out answer. This is an enumerated finite language. A prefix trie
of the same expanded texts would give identical ordinary next-word counts.
Generalization comes from the copy rule and recombination. Intersection
alone cannot restore a possibility missing from the initial set.

## Results

We scored next tokens given true prefixes. Top-1 gives uniform credit
among tied predictions. The position-aware five-gram uses up to four
previous tokens and backs off to shorter contexts at the same position.

| Predictor | Answer noun, 864 cases | All 16,416 positions |
|---|---:|---:|
| Compiled intersections | 100% | 75.09% |
| Position-aware five-gram | 12.50% | 70.39% |
| Copy first or copy last animal | 50% each | — |
| Equal probability for both animals | 50% | — |

The training-only index ran out of matches at the second animal on every
test example. Across all positions, mean surprisal was 0.661 bits per token
for the expanded model and 0.829 for the five-gram. Many fixed words make
the overall score easy. The 864 cases are related template variations.

## Removal and refinement

Withhold the verb alone or the preposition alone and the answer remains
certain in every case. Withhold both and the model splits its probability
equally between the animals. Hiding *above* or *below* has the same effect.
These are missing observations at known positions, not deletions that
shift the sentence. The checks also reject the opposite noun in all 864
complete contexts.

In ex68, removing evidence merged roles. Here removing a constraint
enlarges a set of compatible texts. Reading adds constraints and shrinks
that set. The experiment demonstrates the mechanism in a controlled
language. It leaves open how to discover the space itself in free text,
where ambiguity, unobserved events and corrections make hard exclusion
risky. A useful next test would vary word order and insert distractors
so that copying a fixed slot no longer suffices.

## Replay

Run `python3 experiment.py` to rebuild results.json and run the checks.
Run `./repl.py < example.txt` or `./repl.py`. Each line starts fresh.
Use `*` for one unknown token, including punctuation. The REPL compiles
the masks at startup. No additional packages or downloads are needed.
