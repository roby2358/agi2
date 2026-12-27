# Can Whitman carry a relationship through a phrase?

[Hypothesis 4](../poyaysis/HYPOTHESES.md#4-a-relationship-needs-to-guide-a-whole-phrase) asks what happens after Whitman retrieves the right experience. A vote for *sound* might win the first word. Once the model has written *sound*, how much help does it need to finish the mother's line? None of the five studies below isolates the timing of that help at a fixed total strength.

## What the studies found

[Semantically Conditioned LSTM-based Natural Language Generation for Spoken Dialogue Systems](https://aclanthology.org/D15-1199.pdf) (2015) gave a generator a record of what it still needed to say. A learned gate updated that record as the sentence unfolded. In restaurant and hotel dialogue, the authors reported low rates of missing or redundant information and favorable human judgments of naturalness. This is evidence that a changing record can work in a constrained domain. A price range is much easier to mark as expressed than a memory implied by a sound.

[FUDGE](https://aclanthology.org/2021.naacl-main.276.pdf) (2021) adjusted the odds of candidate next tokens using predictions about the eventual completion. Combining predictors helped the system finish couplets under constraints on meter, rhyme and sentence endings. The authors show how even Shakespeare can fail their automatic checks because of pronunciation or loose rhyme. For Whitman, the useful distinction is between a word that names an experience and one that makes a fitting ending more likely. The couplet experiment tested form.

[DExperts](https://aclanthology.org/2021.acl-long.522.pdf) (2021) steered each decoding step by adding the difference between two language models' logits to the base model's logits. On negative prompts, human judges preferred its positive continuations over competing systems on sentiment, topicality and fluency. The reverse direction proved easier to steer. A general sentiment can color an entire passage, whereas hearing may belong to only one of two people in it.

[Zero-shot Sonnet Generation with Discourse-level Planning and Aesthetics Features](https://aclanthology.org/2022.naacl-main.262.pdf) (2022) compared planned sonnets with and without a step introducing figurative language. Readers gave the full version higher originality and poeticness scores. The version without that step had a modest coherence advantage, with weaker statistical evidence. These judgments can diverge even within one system. Neither rating establishes who experienced an image.

[Evaluation and Large-scale Training for Contextual Machine Translation](https://aclanthology.org/2024.wmt-1.112.pdf) (2024) found that across three language pairs, contrastive scores grouped context-aware systems together above the sentence baseline. Testing what those systems actually generated revealed substantial differences among them. Translation offers more definite answers than poetry, but the study identifies a risk in choosing a generation method solely by how it ranks supplied alternatives.

## Useful findings

- **The timing of guidance remains open.** The dialogue model tracked outstanding content, while FUDGE scored paths toward a desired ending. Both suggest interventions after the first word.
- **Ranking can hide differences in generation.** The translation study distinguished systems by free output that looked similar on contrastive scoring. The sonnet study also found that originality and coherence could move in different directions.

## Proposed Whitman tests

- **Locate the reversal.** Score *sound of the wings* and *sight of the wings* under each opening. Log each BPE token's conditional log probability along its own path. Even *of* follows different histories. Mark where the cumulative preference first changes sign.
- **Isolate timing.** Supply the correct event. Divide the same total vote weight among the first token alone, the phrase or the tokens before a marked clause boundary. Include an unsteered run. Switch to the father in the next clause and check for lingering influence from the mother.
- **Check both directions.** Report hearing and seeing separately. Add pairs with a shared beginning such as *she woke to the* so the first informative choice arrives late.
- **Test free lines.** Use paired random draws. Blind readers to the method and ask which opening fits, allowing *either* and *neither*. Rate coherence separately. Report counts before and after excluding echoes and copied passages, then compare how often a coherent line identifies the correct opening.
