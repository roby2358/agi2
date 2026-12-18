# Poyaysis research roadmap

**Can a machine discover a useful analogy, work out where it holds, and compile what it learns into machinery it can use again?**

We keep coming back to the intertwining equation

$$
F T_A \approx T_B F.
$$

Here F carries a representation from one space to another. The two T operators describe corresponding actions in those spaces. We can act first and then cross, or cross first and then act. Where do the two routes agree? When they disagree, what did we learn about the limits of the analogy?

## What we have tried

| Experiment | What we learned |
|---|---|
| [Ex08 · Recovering analogies](ex08/NOTES.md) | Preserving relations recovered nearly every held-out match on exact graph copies. Rewiring just 5% of destinations erased that advantage in the reported comparison. |
| [Ex09 · Finding gaps](ex09/NOTES.md) and [ex10 · Internal training examples](ex10/NOTES.md) | Repeated structures within one graph can expose missing roles. In a small example, neighboring regions supplied a prototype for a missing treasurer and predicted both of its relationships. |
| [Ex11 · Propagation](ex11/NOTES.md) and [ex12 · Exceptions](ex12/NOTES.md) | Filling a gap can enable another analogy. Permissive rules also propagated errors. An exception without an observable marker could look exactly like a gap. |
| [Ex13 · Trained transformers](ex13/NOTES.md) | The small models memorized training translations and missed every clean held-out translation. Whether intertwiners emerge at greater scale or with more training remains open. |
| [Ex14 · Compiled attention](ex14/NOTES.md) | Frozen heads executed a fitted map faithfully, including its mistakes. |
| [Ex15 · Conversation](ex15/NOTES.md) | A machine with a supplied grammar and explicit graph search learned a spaceship from three sentences. Swapping the captain's and officer's duties changed its answer. |

## Next experiment — competing correspondences

[Ex16](ex16/EXPERIMENT.md) is proposed. Its starting point is a puzzle from ex15. Three maps agreed on the steward. They disagreed about whether the bay corresponded to a province or a decree. How much can we infer when we know who fills a role but remain unsure what that role entails?

Keep a leading answer and its contenders. Track support, counterevidence, coverage and the margin between answers. Ask a question that could change the ranking. Then withdraw the decisive fact and see whether the earlier contenders recover.

The test is whether these scores predict successful transfers on unseen facts. Until we measure that, a score of 0.9 is a structural comparison. Its probabilistic meaning remains untested.

## Where we could go next

These directions are open. The order below suggests dependencies and leaves room for surprises.

### Self-compilation — can a discovery become a reusable operation?

Ex15 fits and compiles a map for each resolved query. Keep the heads it built for kingdom → pack. Ask a paraphrase with graph search disabled and trace which heads answered. Then learn pack → fleet and compile the composition

$$
F_{\text{kingdom} \to \text{fleet}}
= F_{\text{pack} \to \text{fleet}} F_{\text{kingdom} \to \text{pack}}.
$$

Compare that shortcut with an independent kingdom → fleet search. Count searches avoided, errors inherited, parameters added and time spent compiling. Check whether consolidation preserves the behavior of distinct maps.

### Compiled learning on the fly — can the machine change its mind safely?

Once heads persist, introduce a second plausible leader and then a fact that breaks the tie. Which installed computations now depend on stale evidence? Trace the effects through composed maps.

Compare replacing a map, adding heads for a correction ΔF, and retiring the old heads until the ambiguity clears. Retract the new evidence and check that the old behavior returns. Measure update cost, memory growth and interference with unrelated conversations. Keep the test free of gradient updates so we can identify exactly what changed.

### Compiled language analogies — can the machine discover a piece of grammar?

Return to [ex04's CCG parser](ex04/README.md) and [ex15's language questions](ex15/EXPERIMENT.md). Compare “The governor administers the province” with “The province is administered by the governor.” The grammatical subject changes. The semantic roles stay put.

Discover the correspondence from paired utterances, compile it, and try a verb whose passive construction was withheld. Test “The province administers the governor” as a deliberate reversal. If that works, try learning what to retain and what to replace in “And in a hospital?”

### Abstraction by analogy — what survives across many worlds?

Take maps as far as the evidence permits. Compare where they break across kingdoms, corporations, hospitals and packs. Extract the connected relationships that survive. A shared pattern might describe someone administering a subdivision while leaving succession and punishment unspecified.

Give the abstraction a new world and ask it to predict a withheld relationship or identify a useful question. Compare against the best single donor. Track both coverage and specificity so a pattern gets little credit for applying everywhere while predicting almost nothing.

### Reasoning by analogy — can we transfer consequences?

Start with a missing relationship, such as who reports to whom. Then move from a static graph to an event. Show a succession in one fictional organization. Establish the corresponding roles in another and hide what happens when its leader leaves.

Transport the observed change through F and compare the predicted state with the withheld outcome. Include a world that elects a replacement and one that leaves the position vacant. Can the machine recognize when it lacks enough evidence to choose? Keep proposals separate from assertions so a conjecture cannot become its own support.

### Analogies between analogies — can we learn how maps relate?

Composition follows two maps in sequence. Here we want to compare two maps side by side. Suppose F maps a kingdom to a corporation and G maps a fleet to a hospital. Let U align the two sources and V align the two targets. On shared roles, ask whether

$$
V F \approx G U.
$$

Hide one correspondence in G. Can the other three maps help recover it? Compare against fitting G from its own evidence alone. Hold the hidden pair out of every route and track shared evidence so a circular explanation cannot masquerade as a discovery.

## What to carry forward

For each experiment, save a small conversation or worked example, the evidence available at each step, a control that could defeat the proposed explanation, and a reproducible run. Record what failed in NOTES.md alongside what worked.

The most useful question to keep asking is **what would change the machine's mind?** That question connects a rival interpretation in ex16 to the lifetime of a compiled head, the scope of an abstraction and the credibility of a prediction.
