# ex74 · Can the model write its own sentence?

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
