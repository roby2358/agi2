# ex75 · Can the model write its own sentence?

## What we want to show

> The little girl went to the …

The author wrote *park*. Our model wrote *garden*. Both continuations
could make sense. What happens if we let the model finish the thought?

We have seen passages that seem to hold together even when they reuse
familiar phrases. We want to find out whether a compiled model sustains
a topic, a participant or an event across phrases better than a Markov
chain. We also want to know how much of that impression survives when
we account for repetition and verbatim reuse.

**Primary hypothesis.** On identical prompts, blind readers will prefer
continuations from the compiled model with discovered Fs over those from
a variable-order Markov model for continuity of meaning. We expect that
preference to persist among pairs with little verbatim overlap with the
training corpus. Both predictions are open questions.

[Ex67](../ex67/NOTES.md) and [ex71](../ex71/NOTES.md) found that random
directions within selected passage spaces could match or beat discovered
directions on next-token scores. Those directions still used the original
token geometry. Generation gives us another way to separate the effects
of the directions, the space and the decoding rule.

## Five generators

| Generator | Construction | Question |
|---|---|---|
| First-order Markov | Count successors of the last BPE token. Fall back to unigram counts for unseen contexts. | How far does adjacency take us? |
| Variable-order Markov | Use the longest observed suffix up to 16 BPE tokens, backing off one token at a time. | How much can literal context matching explain? |
| Compiled F | Use ex71's uniform passage selection, 12 heads, 16-token context and ridge decoder. | Does the compiled model carry meaning across phrases? |
| Random projections | Replay the same proposed passages and ranks with random orthonormal directions inside each source span space. Repeat head selection and decoder fitting. | How much depends on the particular Fs? |
| Shuffled embeddings | Permute the mapping from token IDs to embedding rows once before discovery. Repeat the compiled F procedure with that mapping fixed. | How much depends on the original token geometry? |

Keep token IDs, corpus order, output labels and decoded text intact in
the shuffle. Apply the same permutation during discovery, fitting and
generation. A consistent relabeling of both corpus and embeddings would
leave the original relationships intact. Record extraction failures and
the ranks and widths that survive each run.

## Generate comparable passages

1. Use the same 5,000 ex71 training stories and frozen ex59 BPE vocabulary
   for all five models. Keep story boundaries intact. Record that the
   compiled models also inherit embeddings estimated on ex59 stories
   and that ex71 refits the decoder on a rolling 200-story buffer.
   Include both corpora in the reuse audit.
2. Reserve 100 fresh stories for decoding calibration and another 500
   for prompts. Exclude earlier fitting and evaluation rows and duplicate
   texts. Freeze the IDs before inspecting generations. Take one prompt
   per story, half from openings and half from interior sentence starts.
   Use 16 BPE tokens and retain the actual continuation for reference.
3. Generate 64 new BPE tokens from each prompt, feeding back the model's
   own output. Save raw IDs, text, seed, prompt source and every decoding
   setting. Repeat with three model seeds. Score generated text separately
   from the prompt. Record early stops and malformed text.
4. Start with greedy decoding and no penalty. This is the primary comparison.
   Repeat with the ex59 repetition penalty of 4 to reproduce the REPL
   experience. Report these separately because count probabilities and
   signed ridge scores react differently to that penalty.
5. To test whether apparent cohesion reflects less randomness, add a
   sampling comparison. Use log probabilities for the Markov models and
   raw scores for the ridge models. Calibrate a temperature per model on
   the calibration set to approach a common feasible mean next-token
   entropy. Report achieved entropy during generation and the fraction
   of contexts with only one available continuation. Never introduce
   unseen successors just to reach an entropy target.

## Measure what holds together

For the primary reader comparison, sample 120 prompt pairs in advance,
balanced across opening and interior prompts and model seeds. Randomize
left and right order, hide model identity and show the common prompt.
Have two readers independently choose left, right or tie for continuity
of meaning. Ask them to judge grammatical coherence separately. Include
a small set of original story continuations as blind reference examples.
Save judgments and report disagreement. If readers are unavailable,
publish the blind comparison set and leave the reader hypothesis open.

| Property | What to record |
|---|---|
| Semantic continuity | Does the continuation follow from the prompt? Do participants and events remain consistent across clauses? Record contradictions and unexplained changes. |
| Grammar | Can a reader follow the sentence structure? Record fragments, agreement problems and broken words separately. Exempt the final length cutoff. |
| Repetition | Repeated 4-gram fraction, longest consecutive loop and distinct tokens per passage. Separate repetition within the output from echoes of the prompt. |
| Novelty | Fraction of generated 4-grams and 8-grams absent from the source corpora. Inspect novel samples for nonsense. |
| Verbatim reuse | Longest contiguous training match, fraction of positions covered by matches of at least 12 tokens, and source story IDs. Mark matches that extend the prompt. |

Use an independent text representation for any automated semantic score.
Reusing the generator's embeddings as the judge could favor the original
geometry. Treat automated scores as diagnostics. A repeated sentence can
score highly for topic similarity while saying nothing new.

## The decisive comparison

Show the complete paired results first. Then report pairs where neither
continuation contains a 12-token training match, followed by pairs where
neither falls into a repeating loop of four or more tokens repeated three
times in succession. Give the number remaining after each filter. These
subsets depend on model output and may favor different kinds of prompts.

Inspect the joins between reused phrases. A model might reproduce
“From that day on,” perfectly and then switch from a fox to an unrelated
child. It might also join two familiar phrases into a coherent new event.
Show examples of both outcomes if they occur, with matching source spans
highlighted. Include failures alongside successes.

Report paired win, tie and loss rates, with 95% intervals from resampling
whole prompts. Keep all ratings and seeds for one prompt together. Break
out openings and interior prompts. Compare the other generators on the
same prompts as secondary tests. Keep next-token accuracy as a reference.

If the advantage disappears outside long copied passages, we have evidence
for phrase reuse. If it survives, examine which distinctions the compiled
model preserves across the joins. If random projections perform equally
well, the particular F remains an open question even if the compiled model
beats both Markov baselines.

## Planned replay

Provide an example.txt and a REPL that generates all five continuations
from one prompt, hides their labels until requested and can reveal source
matches. Save the blind evaluation set separately from the answer key.

## What happened

**The variable-order chain frequently finished a training story. The compiled
model frequently lost track of who the story was about.** Neither observation
settles which text readers prefer. We could measure how the text came
together, and found a problem with our proposed test of originality.

We ran 500 prompts × 3 seeds × 5 generators × 3 decoding rules. All 22,500
continuations reached 64 tokens. The same 500 prompts recur throughout.
The deterministic chains give the same result across seeds.

### Greedy, no penalty

| Model | First token right | Repeated 4-grams | Outputs with loop | Outputs with 12-token match | Tokens covered | Mean longest match |
|---|---:|---:|---:|---:|---:|---:|
| First-order | 28.6% | 86.5% | 100% | 0% | 0% | 7.0 |
| Variable-order | 42.2% | 1.2% | 0% | 100% | 99.7% | 61.9 |
| Compiled F | 20.4% | 60.8% | 54.7% | 33.7% | 13.8% | 9.4 |
| Random projections | 21.2% | 72.7% | 66.7% | 0.9% | 0.2% | 5.6 |
| Shuffled embeddings | 14.3% | 51.6% | 35.5% | 0% | 0% | 6.3 |

Of 1,500 paired F and variable-order outputs, **zero** survived the
12-token exclusion. Zero consequently survived both exclusions. Applying
only the loop exclusion retained 680. There is no estimate of a low-copy
reader preference here. Coverage reached 99.8% on openings and 99.6% on
interior starts for the variable-order chain. Its first-token accuracy
fell from 50.0% to 34.4% across those two groups. F fell from 22.3% to
18.5%. The reference tests only the first unseen token after each prompt.
Many reasonable answers would disagree with the author.

The suffix chain has a feedback mechanism. Once it picks a token from a
unique passage, the new suffix often identifies the same passage again.
Only one observed successor was available on 94.9% of greedy steps.
A match extending the prompt by at least 12 tokens occurred in 99.2% of
outputs. These are exact matches. The index reports a witness even when
multiple stories share a phrase, so we cannot always identify a unique source.

### Read the joins

Prompt 0 ends with “a little boy named Tim. Tim loved to”. The suffix
chain continued **“play with his toy cars. One day, he found a toy car
he had never seen before.”** All 64 generated tokens match row 38837
starting at token 16. The car stays in view and Tim keeps acting on it.
F at seed 710 began “play. She loved to play. The girl named Lily was a
little girl named Lily.” The longest match was eight tokens. The output
is largely new in long stretches and loses Tim immediately.

Prompt 1 asks someone to tell the truth. The suffix chain wrote
**“Lily always remembered the lesson she learned and never hid anything
again.”** Then **“From that day on, the bear became a kind friend to all
the animals in the forest.”** Then **“The bird liked to sing and dance
with them.”** Rows 82237, 24709 and 31916 cover output intervals
[0,33), [30,52) and [45,64). The overlaps let the chain change stories
while finishing grammatical sentences. The bird fits the forest better
than the bear fits Lily's lesson. These are illustrative readings.

### One average hides three different behaviors

| F seed | With long match | With loop | Distinct last 16 tokens across 500 prompts |
|---|---:|---:|---:|
| 710 | 1% | 64% | 54 |
| 711 | 100% | 0% | 46 |
| 712 | 0% | 100% | 3 |

Seed 711 often returned to **“upon a time, there was a little girl
named Lily.”** On prompt 0 this occurs twice with different runs of
quotation marks in between. Our exact loop rule misses that kind of
repetition. Seed 712 produced novel 8-grams 99.96% of the time and still
looped on every prompt. Novelty alone gives a poor account of writing.

### Changing the decoding rule

| Model | 4× repeated 4-grams | 4× coverage | Sample bits/token | Sample loops | Sample coverage |
|---|---:|---:|---:|---:|---:|
| First-order | 30.0% | 0% | 0.857 | 39.3% | 0.7% |
| Variable-order | 5.4% | 54.7% | 0.057 | 0% | 99.7% |
| Compiled F | 20.4% | 0.5% | 0.729 | 9.3% | 10.3% |
| Random projections | 18.4% | 0.9% | 0.771 | 26.7% | 1.7% |
| Shuffled embeddings | 24.6% | 1.0% | 1.609 | 15.1% | 0.1% |

The penalty eliminated qualifying loops in all five generators. F produced
377, 387 and 367 distinct endings. Only 18 paired outputs (six prompts)
survived both filters with the penalty. Sampling retained zero. F repeated
less than first-order Markov under greedy and penalized decoding. Random
projections slightly beat F on penalized repetition and first-token
accuracy. The measurements give no clear advantage to the particular Fs.

We set the target to the midpoint of the shared attainable range on the
100 calibration prompts. All 15 fits reached 1.122 bits at the first
step. During sampling 96.3% of suffix steps were forced. The decoders
quickly visited different contexts, so this comparison did not control
entropy throughout generation. Decoded replacement characters appeared
in 4.5% of F samples, 5.3% of random samples and 23.3% of shuffled samples.
No other condition produced them. This check misses broken words.

## Run record

- We froze the split and pair assignments with seed 75. We excluded ex59
  source rows and the ex62, 63, 66, 67, 70 and 71 splits by ID and stripped
  story text. Interior starts follow sentence punctuation and whitespace
  before a capital letter. We encoded from that start and required 80 tokens.
- Each compiled run used ex71's 48 rounds. The recovered F and random
  heads and decoder weights matched all six ex71 artifacts exactly.
  Of 1,440 proposed extractions per arm, 38 failed for the original
  geometry (also used by random) and 74 for shuffled. All retained 12 heads.
  Changing the seed also changes the final 200 decoder stories. The
  seed comparison cannot isolate head selection from that effect.
- Markov counts use only ex71 training stories. Ties select the lowest
  ID. Sampling uses log counts (normalization cancels), raw ridge scores
  and the same row-ordered random draws by seed. The 4× run uses ex59's
  last 24 tokens including prompt context and its extra loop penalty.
- Audit against both 5,000-story sets separately indexed by story.
  Coverage counts the union of output spans at least 12 tokens long.
  Repetition counts occurrences beyond the first. Echo measures output
  4-grams present in the prompt. Loop length counts whole consecutive
  copies of a block of at least four tokens repeated at least three times.
  A shorter cycle can satisfy this rule through a multiple of its period.
- See [results.json](results.json) for all groups and paired filters,
  [seeds.json](seeds.json) for seed effects, [heads.json](heads.json)
  for widths and ranks and [settings.json](settings.json) for temperatures.
  [continuations.jsonl.gz](continuations.jsonl.gz) contains IDs, text,
  metrics and source witnesses. Index i refers to line 101+i in
  [prompts.jsonl](prompts.jsonl). The first 100 lines are calibration.
  Source spans are zero-based [start, end, story row, source offset]
  with end exclusive. A second generation run reproduced all 45 files
  byte for byte.

## Reader study pending

Give each reader a separate copy of [blind.csv](blind.csv). For meaning,
choose left, right or tie based on whether participants and events follow
from the prompt and remain consistent. Score grammar independently with
the same choices. Ignore the last length cutoff. Use comments for abrupt
changes, contradictions, fragments and broken words. Keep key.json apart
until both readers finish. The file mixes 120 primary pairs with 12
original-versus-suffix controls. We have no independent judgments, so
preference rates, disagreement and prompt-bootstrap intervals remain open.

## Replay

From this directory with the repository environment, TinyStories
samples/data00.json and ex59 scale5000 artifacts available, run
`just cc-run` to rebuild everything on Linux and `just cc-test` to verify.
For chat alone `just cc-prepare` rebuilds the ignored model cache.
Run `./repl.py < example.txt` or `just chat`. Type /help for commands.
The REPL draws one sample at a time, so its random sequence differs
from the 500-prompt batch. Greedy and penalized runs are deterministic.

A useful next test would limit suffix matching to shorter contexts and
measure how often changing just the participant in the prompt changes
who acts later. That would test whether the model carries information
across a join even when the next few words look equally plausible.
