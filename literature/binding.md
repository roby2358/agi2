# Does Whitman remember who heard the birds?

[Hypothesis 1](../poyaysis/HYPOTHESES.md#1-whitman-remembers-the-topic-more-reliably-than-the-witness) predicts that birds will still influence a later line after Whitman loses track of which parent heard them. The strongest precedent comes from experiments that separately changed the words in a distant passage and their order. The other studies help distinguish several ways a witness exchange could succeed or fail.

## Evidence from five studies

**Distance and word order.** [Khandelwal et al. (2018), *Sharp Nearby, Fuzzy Far Away*](https://aclanthology.org/P18-1027/) shuffled, replaced or dropped context words in an LSTM language model. On Penn Treebank and WikiText-2, the model used roughly 200 tokens of context on average, yet shuffling words more than 50 tokens back had little effect on perplexity. That average could hide a large effect on the few predictions that depend on a particular witness. Neither distance gives a threshold for Whitman.

**Immediate sensitivity to roles.** [Lee, Nair and Feldman (2024), *A Psycholinguistic Evaluation of Language Models’ Sensitivity to Argument Roles*](https://users.umiacs.umd.edu/~nhf/papers/RoleReversals.pdf) found that models distinguished plausible from implausible verbs when plausibility depended on which participant acted on which. The models missed selective effects seen in human readers. Both parents can plausibly hear birds, so ordinary knowledge about likely events offers less help in Whitman’s test.

**Unfamiliar participants.** [Chen et al. (2018), *Generalized Schema Learning by Neural Networks*](https://2018.ccneuro.org/proceedings/1036.pdf) trained networks to answer questions about roles in generated stories. Networks trained with a small pool of participants generalized only to familiar fillers. Training with many random vectors enabled generalization to unseen fillers in some architectures. The networks received explicit supervision on role questions. Whitman must express the relationship through its choice of image.

**Changing an association.** [Feng and Steinhardt (2024), *How Do Language Models Bind Entities in Context?*](https://arxiv.org/pdf/2310.17191) intervened on activations in Pythia and LLaMA models. They found evidence that corresponding entities and attributes carry matching vectors that can be manipulated to change which attribute the model retrieves. These experiments establish a causal test for an association. They leave open whether Whitman’s compressed opening retains anything comparable.

**Order as a cue.** [Dai, Heinzerling and Inui (2024), *Representational Analysis of Binding in Language Models*](https://arxiv.org/abs/2409.05448) found that a few activation dimensions encoded mention order. Editing along an order direction could shift retrieval toward another entity’s attribute. Order can therefore help a model track the correct pairing. A preference for the most recent event regardless of the requested witness would produce a different pattern.

## Useful findings

- **Distance can spare the topic while weakening order.** Khandelwal and colleagues found low average sensitivity to distant word shuffles. A witness test needs to target the few words whose meaning depends on that order.
- **Order can also carry the binding.** Dai and colleagues changed retrieval by editing an order representation. A clause reversal alone can disturb both the cue and the assignment.

## Proposed Whitman tests

- Cross both assignments with both clause orders. Query each parent separately. Score a full exchange only if both parents switch sensory preferences correctly under both orders.
- Measure the same contrasts immediately, after one identical intervening line and once both events leave the 257-position window. An immediate failure leaves no evidence of decay.
- Track bird imagery against unrelated openings separately from the log odds of sound versus sight. Compare native predictions with recent phrases alone and an unordered opening average. Check that the average is identical across swaps.
- Repeat with fresh names and verbs. Score literal recall alongside new images such as a song or a passing shadow. A gap would help locate where the association stops guiding generation.
- With the intervening text fixed, transplant the opening state between paired runs, then repeat with recent state alone. Record which intervention switches both witnesses while preserving the bird preference.
