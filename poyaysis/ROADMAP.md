# Poyaysis research roadmap

**Can a machine find a useful analogy anywhere in a large collection of interconnected semantic spaces, explain why it chose that analogy, and compile what it learns?**

## Where we stand

In small, controlled worlds we can [compare competing interpretations](ex16/NOTES.md), [reuse compiled analogies](ex17/NOTES.md) and [revise a known map with a LoRA](ex23/NOTES.md) without gradient updates. We can also [learn a grammatical transformation](ex21/NOTES.md) once someone supplies the sentence structure. The open question is how to find the right correspondences when nobody tells us which worlds to compare.

[Ex24](ex24/NOTES.md) searched 3,000 synthetic roles in under 100 ms at the 95th percentile on the test machine. Three contenders per space preserved 88.6% of valid reference answers on small slices. Direct comparison beat the default multi-hop method. In the language trial, just 58 words occurred as endpoints in four extracted passage types.

## Next experiments

**Ex25 · Give the words relationships.** Start with 1,000 words, then 3,000. How many have enough independent evidence to support a new question? Track word forms, senses, roles and disconnected components separately. Compile the index and test it on passages withheld from discovery.

**Ex26 · Find the right evidence without exploring every path.** Test pruning on graphs with different relation dictionaries. Keep direct comparison as a control. Aim to recover 95% of valid reference answers while keeping the 95th percentile below one second. Save the first point where each lost answer was discarded.

### PJPD queue

Favor compiled artifacts that run after restart. Give each experiment a short reproducible CPU run, an example and a failure test. Reserve long training runs for a separate decision.

| Priority | Experiment | Ticket |
|---:|---|---|
| 93 | Ex25 · Relational vocabulary | `groundwords-8ffz` |
| 90 | Ex26 · Search pruning | `searchprune-zdvg` |
| 87 | Ex27 · Phrase discovery | `phrase-yk6r` |
| 84 | Ex28 · Event roles | `whodidwhat-u9vb` |
| 81 | Ex29 · Follow-up questions | `followups-8kqa` |
| 78 | Ex30 · A complete compiled exchange | `exchange-mh2y` |
| 75 | Ex31 · Automatic adapter installation | `writeadapter-9zcs` |
| 72 | Ex32 · Shared adapter basis | `sharedbasis-sbns` |
| 69 | Ex33 · Geometric scoring | `geoscores-a9qg` |
| 66 | Ex34 · Question selection | `askbetter-m4v2` |
| 63 | Ex35 · Limits of abstractions | `limits-uqs9` |
| 60 | Ex36 · Discovering analogies between analogies | `findsquares-q4jh` |

## Language discovery — can the machine discover a noun phrase?

Give it a collection of utterances like these, one at a time.

> The governor appoints the treasurer.\
> The captain appoints the officer.\
> The chief physician appoints the director.\
> The director consults the chief physician.

Where does the machine think one interchangeable unit ends and another begins? Can it discover that *chief physician* moves together and occupies positions also open to *captain*? What happens when it encounters *chief engineer* and *the physician*?

Start with word boundaries and sentence boundaries. Withhold grammatical labels, phrase boundaries and semantic roles. Use [ex04's CCG grammar](ex04/README.md) as one independent check after discovery.

1. Find spans that can replace one another across several contexts. Keep competing boundaries when the evidence is weak.
2. Hold out entire combinations of verbs and participants. Predict which spans can fill each gap, including phrases that have appeared only on the other side of a verb.
3. Compare against word frequency, immediate neighbors and fixed sentence positions. Repeat with invented names and without articles.
4. Ask where the pattern breaks. A captain can appoint an officer. A province fits the same grammatical slot in “the province borders the coast.” Can the machine separate grammatical interchangeability from plausible actions?

**What would count as progress?** A discovered grouping should predict substitutions in unfamiliar sentences better than the simple controls. If the gain disappears when we remove *the*, we have learned something useful about the cue the machine relied on. Try richer contexts before compiling the grouping.

## From phrases to meaning

### Can we discover who did what to whom?

Give the machine paired descriptions of the same event. Start with “The captain follows the officer” and “The officer is followed by the captain.” Supply the pairing, leave the argument slots hidden, and let the machine propose what moved and what stayed fixed.

Then introduce “The officer follows the captain” and “The officer is **not** followed by the captain.” The first reverses the participants. The second denies the event. A useful representation must distinguish both from the original, even when all the important nouns recur.

Test new verbs, longer phrases and different word orders separately. Once the correspondence transfers, remove the pairing hints and see whether shared situations provide enough evidence to recover it.

### Can a conversation teach the machine what to carry forward?

> Who runs the theater?\
> And the gallery?

Now change the first question to “Who designed the theater?” The same fragment should request a different relationship. Try a third conversation in which two earlier questions could supply the missing verb.

Learn from complete questions paired with abbreviated exchanges. Hold out a whole topic and test whether the machine can reconstruct the intended question, recognize ambiguity and ask for the one missing distinction. Record the reconstructed meaning before rendering a reply.

## From discoveries to compiled artifacts

### Compile one complete exchange

Start with a sentence the machine can interpret using its discovered phrases and roles. Compile the accepted transformations into attention heads, save the weights and vocabulary, and load them in a fresh process with discovery disabled.

Use a new sentence to check every stage. Which words were grouped? Which participant acted? Which analogy supplied the answer? Which operations still required handwritten code? Compare the compiled result with the original reasoning trace, including cases where the original was wrong.

### Can the machine decide when to write a LoRA?

Introduce evidence that puts two interpretations in contention. Ask which observation would separate them. Let the user answer, then have the machine choose whether to keep both candidates, install an update or retire a mapping.

Vary the adapter rank. Check the winning answer, the full output vector and unrelated conversations. Retract the evidence and replay every dependent question. A convincing demonstration would show the machine discovering **which projection needs to change**, detecting when that projection cannot express the change, and restoring the previous behavior on withdrawal.

### Can many discoveries share a small amount of machinery?

Collect updates from different conversations. Look for recurring directions in their matrices and try expressing new updates in a shared basis. Compare against separate adapters at the same storage budget. Measure how much survives when one fact is corrected and only some of the shared operations should change.

## When should we trust an analogy?

These questions can run alongside the language experiments. Their answers should guide what we allow the machine to compile.

| Open question | Experiment that could change our minds |
|---|---|
| Does geometry tell us more than counting relationships? | Compare residuals with exact endpoint matching on incomplete, unequal graphs. Score unseen facts by strength, coverage and margin. |
| Which question is worth asking? | Give competing strategies the same question budget. Measure final accuracy, unresolved cases and confident errors, including when the user answers “I don't know.” |
| Can we discover an abstraction's limits? | Give several organizations the same leadership structure and different succession procedures. Hide the next event. See whether the machine discovers which missing fact matters before predicting a successor. |
| Can the machine find analogies between analogies? | Give it a collection of partial maps without identifying which four belong together. Hide a correspondence from every route. Compare recovery with direct search and repeat after duplicating a source of evidence. |

## The conversation we are aiming for

> **Human** The chief navigator is appointed by the council.\
> **Human** On the island, the elders choose the pathfinder.\
> **Human** Who is like the chief navigator?\
> **Machine** The pathfinder is a candidate. Both are chosen by a group. I don't know whether their duties match.\
> **Human** What would help you decide?\
> **Machine** What does the chief navigator do?\
> **Human** The chief navigator plans sea routes. The pathfinder settles disputes.\
> **Machine** The appointment analogy still holds. I would drop the comparison of their duties.

The test comes in the **next** conversation. Can the machine reuse what it learned about language and appointment, leave the unsupported duties behind, and show us exactly what it kept?
