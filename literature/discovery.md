# Can Whitman discover a reusable witness exchange?

[Hypothesis 7](../poyaysis/HYPOTHESES.md#7-we-can-discover-a-reusable-intertwiner-from-worked-examples) asks whether a map learned from examples carries an exchange of people into an exchange of experience owners. Three claims need separate evidence. The map respects the exchange, it retains who saw what, and Whitman uses that information to choose a later image.

## What the papers establish

**Solving for compatible maps.** [Finzi, Welling and Wilson (2021)](https://proceedings.mlr.press/v139/finzi21a.html) turn equivariance requirements into linear constraints on layer weights. A basis for the null space describes the available linear maps. They recover familiar layers and demonstrate advantages over unconstrained models in physics applications. The experimenter supplies both group actions. Even a complete solution space leaves open which map carries the experience a reader cares about.

**Learning what to share.** [Zhou et al. (2021)](https://arxiv.org/abs/2007.02933) learn patterns of weight sharing across tasks. Their parameterization can express the sharing needed for any finite group, and their image experiments recover useful structure for common transformations. The representational guarantee says what the method can encode. It gives no sample threshold for recovering the right structure from a small set of poems.

**Testing transfer through intervention.** [Feng and Steinhardt (2024), section 5 and Table 2](https://arxiv.org/pdf/2310.17191) disrupted entity–attribute bindings in a capitals task and restored performance with activation differences estimated on other tasks, including matching colors to shapes. Zero and randomly oriented replacements left accuracy near chance. This is evidence that a binding operation can transfer across wording and content within a model. The target has explicit factual answers. Several images might plausibly fit a poem.

**Specifying what an intervention should do.** [Geiger et al. (2025)](https://www.jmlr.org/papers/v26/23-0058.html) formalize how interventions in a detailed model can correspond to interventions in a simpler causal account. Their framework allows graded agreement. For Whitman, the simpler account could assign each perception to its witness. The theory leaves the proposed correspondence between witnesses and internal states to be tested.

**Checking the downstream task.** [Lenc and Vedaldi (2015), Figure 6](https://arxiv.org/pdf/1411.5908) compared ways of predicting how visual features change under image transformations. From the third convolutional layer onward, one method reconstructed features more accurately while another yielded lower classification error. The discrepancy motivates measuring line choice independently of representation error. Its size in language remains unknown.

## Useful findings

- **A constraint can guarantee an exchange.** Finzi and colleagues show how to impose it. Lenc and Vedaldi found that feature reconstruction and downstream success can favor different methods.
- **A binding can transfer across tasks.** Feng and Steinhardt recovered an association with interventions estimated elsewhere. This suggests holding out entire kinds of experiences when testing Whitman.

## Proposed Whitman tests

1. Count independent passages by verb family before fitting. Keep every exchange and paraphrase with its source. Reserve whole families and fresh participants. If too few families remain, label the result a controlled demonstration.
2. Define the owner swap independently. Fit a linear map by least squares on construction pairs and freeze it. Compare with a second fit constrained to the intertwiner space. For the constrained fit, commutation follows by construction. Judge transfer by witness recovery and line choice.
3. Exchange only stored owners and keep the passage fixed. Compare the resulting image preference with a rerun after exchanging people in the text. Include passages where both people share the topic but only one saw the image.
4. Report exchange error, witness accuracy, paired image preference and blinded line fit by family, with abstentions and exclusions. Compare lookup, cosine similarity, uniform attention and shuffled bindings. A constant symmetric output can achieve zero exchange error. Require correct attribution in both versions of each pair.
