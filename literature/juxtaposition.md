# Can one image carry two themes?

[Hypothesis 6](../poyaysis/HYPOTHESES.md#6-two-distinct-themes-can-produce-a-connection-that-averaging-loses) asks whether keeping *sea* and *city* separate helps Whitman discover an image that depends on both. Consider *At six the crowd ebbs from the platforms*. The station gives the water’s motion a human subject. A reader could explain that connection without guessing the exact prompts. Another reader could guess both prompts from a list of objects. These outcomes need separate scores.

## Evidence from five studies

**What the combination adds.** [Kunda, Miller and Claire (1990), *Combining social concepts*](https://www.sciencedirect.com/science/article/pii/036402139090009L) asked people to describe combinations such as a Harvard-educated carpenter. Participants offered causal explanations and attributed qualities to the combination that they had omitted from descriptions of either constituent alone. Ratings for the constituents only partly predicted ratings for the combination. The experiment gives a way to identify an unexpected contribution from pairing. It leaves open whether averaging model states would lose that contribution.

**Where a reader finds the connection.** [Mueller et al. (2017), *Reading English-Language Haiku*](https://bop.unibe.ch/index.php/JEMR/article/view/3534) tracked readers’ eyes across three-line poems. Reading and rereading patterns revealed where the poem divided into two images and, less clearly, whether the images were linked by context and action or by a more abstract association. A reader may integrate images across a line break. Eye movements alone cannot tell us which connection the reader made.

**A link between topics.** [Sevegnani et al. (2021), *OTTers*](https://aclanthology.org/2021.acl-long.194.pdf) collected dialogue turns that connect two given utterances through an intermediate concept. A model using knowledge graphs outperformed a standard GPT-2 decoder on both in-domain and out-of-domain splits. Recovering a reference concept rewards a particular route between topics. Several equally convincing poetic images could take different routes.

**A verb can change the image.** [Chakrabarty et al. (2021), *MERMAID*](https://aclanthology.org/2021.naacl-main.336.pdf) generated metaphors by replacing verbs in literal sentences. In a poetry evaluation, readers preferred versions with generated metaphors in 68% of comparisons with versions without metaphors. Preference leaves open whether readers can identify both themes or explain how they interact.

**Simultaneous constraints.** [Yang and Klein (2021), *FUDGE*](https://aclanthology.org/2021.naacl-main.276.pdf) combined predictors for meter, rhyme and line endings during couplet completion. On 154 opening lines, 44% of completions passed the automatic checks, compared with 21% for fine-tuning. This establishes that multiple predictors can guide a single continuation. Two themes lack the clear success criteria of a rhyme test.

## Useful findings

- **A combination can invite a new causal explanation.** In the Kunda study, readers attributed properties to a pairing that they had omitted from both individual descriptions.
- **A connection can span lines.** The haiku study located reading effort around the division between images. MERMAID suggests that a single change of verb can also alter how readers receive a poem.

## Proposed Whitman tests

- Compare averaging, alternating and simultaneous scoring at equal state size and steering strength. Generate from each theme alone too. Check whether *ebbs* already dominates with *sea* alone.
- Replace *sea* with *forest*, then separately replace *city* with *orchard*. Hold the opening and sampling seeds fixed. Ask which details of the action change with each replacement.
- Remove theme names and hide prompts. Ask readers to name both themes, describe the connection and underline the supporting words. Score each response separately. Allow evidence across adjacent lines.
- Compare intact passages with shuffled pairings of lines from different samples for the same prompts. If readers still recover both themes but explain fewer connections after shuffling, the original arrangement contributed something beyond topic coverage.
- Report unfamiliar pairs and pairs with no obvious link separately. Let readers record no connection and rate fluency independently so a forced metaphor cannot win on novelty alone.
