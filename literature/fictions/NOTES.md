# Plausible Fictions: Hallucination as Coherent Forward Projection

Why getting a compiled model to **hallucinate**—to generate a *plausible fiction*—is a milestone rather than a defect.

In large language models, "hallucination" is usually treated as a safety or factuality failure. In a zero-gradient compiled system like `whitman` or `teddy`, however, **plausible fiction is the exact target between two failure modes**:

- **Verbatim replay (too rigid):** copying memorized n-grams or associative-memory corridors from the training corpus.
- **Incoherent drift (too loose):** leaving the training corridors and collapsing into ungrammatical or semantically disconnected soup.

A **plausible fiction** is a continuation that *never occurred in the training corpus*, yet remains **grammatically complete**, **internally consistent** (entities, roles, and relations persist across sentences), and **statistically faithful to the world's regularities**. In cognitive science, predictive processing, and AI theory, this is not a quirk of neural networks—it is the core mechanism of imagination, planning, and thought.

---

## 1. Hallucination as a Structural Feature, Not a Bug

Several theoretical and empirical results show that hallucination is mathematically inseparable from generalization and creative recombination:

- **Statistical inevitability (Good–Turing missing mass).** Kalai and Vempala (2023) prove that any statistically *calibrated* generative model must hallucinate arbitrary facts at a rate bounded below by the fraction of facts seen only once in training. Smoothly generalizing beyond observed data *requires* assigning mass to plausible-but-unseen combinations.
- **Computability limits.** Xu, Jain, and Kankanhalli (2024) formalize hallucination via algorithmic learning theory and show that no computable general-purpose model can eliminate inconsistency with an arbitrary ground-truth world.
- **Shared internal geometry with creativity.** Mechanistic interpretability work (*Creativity and Hallucinations Share Mechanisms in LLMs*, 2026) finds that internal activation directions supporting creative generation align geometrically with hallucination-prone directions. Suppressing hallucination aggressively induces semantic overfitting and diversity collapse (*Hallucination as a Feature, not a Defect*, 2026; Jiang et al., 2024).

**Takeaway for us:** We do not want to suppress the generative leap; we want to *structure* it so that when the model steps off the training manifold, its relational state and grammar keep the invented continuation coherent.

---

## 2. Constructive Memory and Episodic Simulation

In cognitive neuroscience, human memory is not a literal recording device—it is a **plausible-fiction engine** built to imagine futures:

- **Constructive Episodic Simulation Hypothesis.** Schacter and Addis (2007) argue that episodic memory evolved to extract and flexibly recombine elements of past experience into novel future scenarios. The same core brain network (hippocampus + medial prefrontal cortex) activates when remembering the past and imagining the future.
- **Confabulation as the price of recombination.** Schacter et al. (2018) show that memory distortions and confabulations arise from the exact same flexible recombination machinery that enables planning and counterfactual simulation.

**Takeaway for us:** Recombining an entity from one passage with an event schema from another—while keeping roles and bindings intact—is literally how biological constructive simulation works.

---

## 3. Perception as "Controlled Hallucination" & World-Model Dreams

- **Predictive Processing.** Andy Clark (2013) and Anil Seth (2014, 2018, 2021) frame everyday perception as **controlled hallucination**: a top-down generative model continuously predicts sensory causes, and bottom-up prediction error reins those predictions in. When sensory constraints are decoupled (dreaming, imagination, reading fiction), the same generative loop produces unconstrained—but still structured—internal worlds.
- **World Models.** Ha and Schmidhuber (2018) showed that a generative recurrent model (MDN-RNN) trained on environment rollouts can decouple from reality and run entirely inside its own **hallucinated dream**, producing trajectories coherent enough to train a control policy that transfers back to the real environment.

**Takeaway for us:** Our looping core is a tiny language world model. Running it forward without copying a specific training passage is "dreaming" in text—the test is whether the dream obeys the physics (entities, roles, syntax) of the training world.

---

## 4. Cogent Confabulation (Closest to Compiled Architectures)

Robert Hecht-Nielsen's **Confabulation Theory** (2005, 2007) is unusually close to our zero-gradient compiled approach:

- **Knowledge links.** All knowledge is stored as unidirectional, co-occurrence-weighted links between discrete symbol modules—no backpropagation required.
- **Cogency maximization.** Rather than strict logical deduction, each module resolves a thought by selecting the symbol that maximizes **cogency**—joint contextual fit across active upstream modules ($p(\text{context} \mid \text{symbol})$, the "duck test").
- **Confabulation as the primitive of thought.** In Hecht-Nielsen's framework, *every* coherent continuation—sentence completion, visual recognition, planning—is a cogent confabulation: filling in the most mutually consistent symbol given partial evidence.

**Takeaway for us:** Our compiled relational matrices, multi-head associative memory, and soft CCG constraints already act like a cogency-maximizing confabulation system. The missing ingredient for rich plausible fictions is **decoupling slot fillers from verbatim surface strings** so the model can recombine *roles* across stories rather than replaying a single corridor.

---

## 5. "Plausible Fictions" as an Explicit Research Term

Beyond general hallucination research, several communities use the exact phrase **"plausible fictions"** as a technical term:

- **Fictionality in LLMs:** Roland & So (2026, *Generative AI & Fictionality*) argue that training on novels gives language models the specific capacity to fabricate *plausible yet not actually real* characters and worlds. Elkins (2026, *The AI Fiction Paradox*) notes that even large models struggle with **narrative causation**—pairing local surprise with retrospective inevitability—while *FlawedFictions* (2025) benchmarks long-range consistency via plot-hole detection.
- **Explainable AI (Plausibility vs. Faithfulness):** A dedicated XAI literature (*Faithfulness vs. Plausibility*, 2024; *From Plausible to Actionable*, 2026) treats LLM self-explanations as *plausible fictions*: coherent rationales that satisfy human listeners without reflecting the model's actual internal computation.
- **Split-Brain Neuroscience (Gazzaniga's "Interpreter"):** Michael Gazzaniga's split-brain studies showed that the human left hemisphere routinely invents *plausible fictions*—smooth, confident post-hoc narratives—to explain behaviors initiated by the right hemisphere without conscious access to the real cause.
- **Literary Theory (Fictionality vs. Lies):** Catherine Gallagher (*The Rise of Fictionality*, 2006) traced the emergence of *plausible fictions* in the modern novel as a third category distinct from both factual reports and deceptive lies: believable, internally coherent worlds that everyone knows are invented.

---

## 6. What a "Plausible Fiction" Milestone Looks Like for `teddy` and `whitman`

To tell a genuine **plausible fiction** apart from either memorization or gibberish, we can evaluate generated passages on four criteria:

1. **Novelty (not replay):** Low verbatim 4-gram / 5-gram overlap with the training corpus, and novel entity–predicate combinations that never co-occurred in training.
2. **Grammatical closure:** High rate of complete `S` clauses under our compiled CCG parser (already boosted $3.4\times$ by soft CCG in `ex134c`).
3. **Entity & role persistence:** Entities introduced in sentence 1 remain active with consistent roles across sentences 2–4 (e.g., if *Lily* loses a *red ball*, subsequent sentences track *Lily* and *the ball* rather than drifting to unrelated characters).
4. **World-model plausibility:** Predicates and transitions respect the corpus's relational regularities (a hungry bear eats berries or honey, not a bicycle; a lost object can be searched for and found).

When `teddy` can take a fresh prompt—say, combining a character from one LittleStories tale with a setting or object from another—and carry a 3–5 sentence story forward that passes all four checks without gradient descent, we will have crossed the **plausible fiction** milestone.

---

## References

- **Clark, A. (2013).** "Whatever next? Predictive brains, situated agents, and the future of cognitive science." *Behavioral and Brain Sciences*, 36(3), 181–204.
- **Elkins, K. (2026).** "The AI Fiction Paradox." arXiv (March 2026).
- **Gallagher, C. (2006).** "The Rise of Fictionality." In F. Moretti (Ed.), *The Novel, Vol. 1: History, Geography, and Culture*, Princeton University Press, pp. 336–363.
- **Gazzaniga, M. S. (2000).** "Cerebral specialization and interhemispheric communication: Does the corpus callosum enable the human condition?" *Brain*, 123(7), 1293–1326. (Left-hemisphere "Interpreter" and post-hoc confabulation.)
- **Ha, D., & Schmidhuber, J. (2018).** "World Models." [arXiv:1803.10122](https://arxiv.org/abs/1803.10122).
- **Hecht-Nielsen, R. (2005).** "Cogent Confabulation." *Neural Networks*, 18(2), 111–115.
- **Hecht-Nielsen, R. (2007).** *Confabulation Theory: The Mechanism of Thought*. Springer.
- **Jiang, X., Tian, Y., Hua, F., Xu, C., Wang, Y., & Guo, J. (2024).** "A Survey on Large Language Model Hallucination via a Creativity Perspective." [arXiv:2402.06647](https://arxiv.org/abs/2402.06647).
- **Kalai, A. T., & Vempala, S. S. (2023).** "Calibrated Language Models Must Hallucinate." [arXiv:2311.14648](https://arxiv.org/abs/2311.14648).
- **Roland, J., & So, R. J. (2026).** "Generative AI & Fictionality: How Novels Power Large Language Models." arXiv (March 2026).
- **Schacter, D. L., & Addis, D. R. (2007).** "The cognitive neuroscience of constructive memory: remembering the past and imagining the future." *Philosophical Transactions of the Royal Society B*, 362(1481), 773–786.
- **Schacter, D. L., Carpenter, A. C., Devitt, A., Roberts, R. P., & Addis, D. R. (2018).** "Constructive episodic simulation, flexible recombination, and memory errors." *Behavioral and Brain Sciences*, 41, e32.
- **Seth, A. K. (2014).** "A predictive processing theory of sensorimotor contingencies: Explaining the puzzle of perceptual presence and its absence in synesthesia." *Cognitive Neuroscience*, 5(2), 97–118.
- **Seth, A. K. (2021).** *Being You: A New Science of Consciousness*. Dutton / Faber & Faber.
- **Xu, Z., Jain, S., & Kankanhalli, M. (2024).** "Hallucination is Inevitable: An Innate Limitation of Large Language Models." [arXiv:2401.11817](https://arxiv.org/abs/2401.11817).
- **"Faithfulness vs. Plausibility: On the (Un)Reliability of Explanations from Large Language Models" (2024)** & **"From Plausible to Actionable: A Position on LLM Self-Explanations" (2026).**
- **"Finding Flawed Fictions: Evaluating Complex Reasoning in Language Models via Plot Hole Detection" (2025).** (*FlawedFictions* benchmark.)
- **"Hallucination as a Feature, not a Defect: Evaluating a multi-agent architecture to transform speculative language-model outputs into testable scientific hypotheses" (2026).** [arXiv:2608.19206](https://arxiv.org/abs/2608.19206).
- **"Creativity and Hallucinations Share Mechanisms in LLMs" (2026).** [arXiv:2611.35273](https://arxiv.org/abs/2611.35273).
