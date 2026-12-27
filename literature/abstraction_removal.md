# What remains after the surf?

[Hypothesis 5](../poyaysis/HYPOTHESES.md#5-selective-removal-lets-an-image-develop-without-losing-its-subject) asks whether Whitman can loosen the hold of a finished image while keeping the speaker's memory active. A line about the surf may express the sea and the act of remembering at once. Subtracting everything the line shares with the opening could erase the very connection the next line needs.

## Evidence from generation studies

[Yi et al. (2018), *Chinese Poetry Generation with a Working Memory Model*](https://arxiv.org/pdf/1809.04306) store salient material from earlier lines and track how often the generator reads each supplied topic. Readers rated the full model's quatrains higher than the comparison systems on coherence and relevance. Those judgments cover the whole system. Counting reads gives an estimate of topic use, but a poet may return to the same topic several times to develop it.

[Zheng et al. (2018), *Modeling Past and Future for Neural Machine Translation*](https://aclanthology.org/Q18-1011.pdf) maintain separate recurrent states for translated and remaining content. They test learned subtraction in the update to the remaining content. The combined approach beat a conventional coverage model on translation quality and alignment error. Translation supplies a finite source that the output should cover. The study leaves open whether projecting away a completed line works when the next image must go beyond the source.

[Wen et al. (2015), *Semantically Conditioned LSTM-based Natural Language Generation for Spoken Dialogue Systems*](https://arxiv.org/pdf/1508.01745) use a learned gate to turn down individual entries in a dialogue act as the response unfolds. The generator learned when to switch off requested attributes without word-level alignment labels and performed competitively in two domains. The input already separates attributes such as price and location. Finding equally separable details in a poem is an additional problem.

[See, Liu and Manning (2017), *Get To The Point*](https://arxiv.org/pdf/1704.04368) accumulate attention across source positions and penalize overlap with earlier attention. Adding coverage reduced repeated phrases in news summaries. The source stays available throughout generation. This gives a reason to try keeping the opening intact and changing how Whitman consults it. A paraphrase can still repeat an idea using different source words.

[Welleck et al. (2020), *Neural Text Generation with Unlikelihood Training*](https://arxiv.org/pdf/1908.04319) trained generators to lower the probability of undesirable tokens and repeated sequences. They reduced repetition while maintaining perplexity. Their intervention requires training. A penalty applied only during decoding offers a cheaper control for Whitman, though its effect must be measured separately.

## Useful findings

- **Coverage can reduce repetition while leaving the source available.** See and colleagues changed the cost of rereading. This gives selective subtraction a strong, reversible control.
- **A read and a completed thought are different events.** Yi and colleagues tracked topic use. Wen and colleagues had separately identifiable attributes to retire. Whitman needs a criterion for when an image has done its work.

## Proposed Whitman tests

- Hold the surf line fixed across *I remember the sea* and *my sister remembers the sea*. Compare continuations about salt on my coat and on hers. Check whether changing who remembers changes the preference before and after removal.
- Compare an unchanged opening, uniform decay, selective subtraction, reduced attention to covered words and a repetition penalty. Match the size of the state change for decay and subtraction. Repeat subtraction with a line from another poem to test whether alignment matters.
- Give readers the opening, surf line and one anonymous continuation. Ask them to classify it as restatement, related development or drift and separately identify who remembers. Include paraphrases of the surf with no shared nouns.
- Report all three rates and witness accuracy alongside repeated phrases. Favor selective removal only if it increases related development over the simpler controls without increasing drift or weakening witness accuracy.
