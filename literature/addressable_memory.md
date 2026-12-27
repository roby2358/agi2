# Can a witness serve as an address for an experience?

[Whitman’s second hypothesis](../poyaysis/HYPOTHESES.md#2-keeping-the-participants-separate-preserves-who-did-what) asks whether two small records preserve the difference between *mother heard* and *father saw* better than one equally large summary. The studies below give ways to test three separate abilities. Can Whitman store the right experience under each name, select the requested witness, and use what it reads to change a line? None settles the comparison at Whitman’s memory budget.

## Evidence from five studies

**Selecting a record.** [Miller et al., Key-Value Memory Networks for Directly Reading Documents](https://arxiv.org/pdf/1606.03126#page=6) used different representations for matching a question and returning information. On WikiMovies questions answered from Wikipedia documents, the key-value network ranked the correct answer first 76.2% of the time, compared with 69.9% for the memory network (Table 2). Both systems had multiple memories. The result leaves open whether splitting a single summary helps.

**Inspecting the stored value.** [Henaff et al., Tracking the World State with Recurrent Entity Networks](https://arxiv.org/pdf/1612.03969#page=7) tied memory keys to entity embeddings in a diagnostic experiment. After one story, the authors inspected which words each slot favored through the decoder. The milk’s slot indicated its final location, and the other slots tracked locations even for entities the question never mentioned. This example illustrates how to check both witnesses before querying either. It gives no estimate of how often an update corrupts a neighboring record.

**Returning to a participant.** [Ji et al., Dynamic Entity Representations in Neural Language Models](https://arxiv.org/pdf/1708.00781) updated an entity’s vector as mentions accumulated and modeled which entity would appear next. EntityNLM improved test perplexity over recurrent and five-gram baselines. A model could gain by predicting repeated names more accurately while still confusing what each person experienced.

**Testing transfer.** [Kim and Schuster, Entity Tracking in Language Models](https://arxiv.org/pdf/2305.02363) asked models for box contents after a sequence of operations. Fine-tuned T5 showed some transfer to unfamiliar objects and longer sequences, with performance declining on harder splits. Box contents have explicit update rules. A passage can change the requested witness while leaving both experiences unchanged.

**Changing a binding.** [Feng and Steinhardt, How do Language Models Bind Entities in Context?](https://arxiv.org/pdf/2310.17191) intervened on activations in Pythia and LLaMA models. Changing vectors that linked entities and attributes could change which attribute the model returned. These interventions provide a precedent for testing causality. Whitman may encode the association differently.

## Useful findings

- **An address and a value can be tested independently.** Miller and colleagues separated the two in the architecture. Feng and Steinhardt showed that changing an association can change retrieval.
- **Reading one record leaves the others untested.** Henaff and colleagues inspected slots for unqueried entities. This gives us a way to catch an overwrite before the next question.

## Proposed Whitman tests

- Give one 64-dimensional summary and two 32-dimensional records identical spans. Count keys in the budget. Reverse clause order independently of swapping verbs. Inspect both stored actions after each clause for accidental overwrites.
- Ask for mother, father, then mother again without rewriting either record. Compare literal lookup, shuffled bindings and the [compiled read](../poyaysis/ex97/ex97u/NOTES.md). On unseen names the compiled read won 90 of 90 comparisons with mean matching mass of only 0.646. Report both measures separately for familiar and held-out names.
- Hold the passage fixed. Force the correct record first, then supply the correct action directly. Rescue at the first step implicates selection. Rescue only at the second implicates the stored or decoded value. If neither helps, inspect how the read affects generation.
- Swap only the values and require both witnesses’ *sound* versus *sight* preferences to reverse. Reserve those words and candidate lines for evaluation. Repeat after the opening leaves the context window.
