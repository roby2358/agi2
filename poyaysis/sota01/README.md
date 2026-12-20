# Poyaysis · SOTA

From `poyaysis/sota`, run `./repl.py` for interactive chat. Type `/help` or paste lines from [example.txt](example.txt). To watch the entire run, use `cat example.txt | ./repl.py`. Requires Python 3.11+ with NumPy and the adjacent experiment artifacts. Set PYTHON to select an interpreter. No model download, training or network access is needed.

## Try changing the evidence

```text
> Who in an expedition is like a king?
+ Tied — captain or scientist. Try /ask.
> kingdom | A king appoints a governor.
> expedition | A captain appoints a coordinator.
> Who in an expedition is like a king?
+ Captain. Shared — appoints, leads.
> Why?
> /undo
> Who in an expedition is like a king?
+ Tied — captain or scientist. Try /ask.
```

Use `/facts expedition` to see what survived. Each teaching line is atomic. Facts last until reset or exit. A world can hold 64 distinct facts. Give a source explicitly if names overlap, as in “Who in a hospital is like kingdom/king?”

## Ask about a missing duty

After the undo above, the king still appoints a governor. The expedition records say only that both candidates direct it.

```text
/gaps
/ask
/answer unknown
/contenders
/answer captain
/why
/facts expedition
Who in expedition is like a king?
```

When recorded features cannot separate the candidates, the reader looks for an outgoing source duty missing from every remaining candidate. It asks about the first eligible duty in alphabetical order. The answer selects a role for this conversation. It leaves scores and facts alone, so the final comparison ties again. Teach a statement to supply lasting evidence within the session.

## Override a live projection

```text
/install kingdom/king -> expedition/scientist
Who in expedition is like a king?
/why
/adapter
/rollback kingdom -> expedition
/undo
```

A live override replaces one source column with a one-hot target by adding a rank-one correction to the compiled weights. Other source columns stay intact. Each directed pair supports one active override. Installing another replaces it. Choose existing roles in worlds with at least some shared structure. The override follows role names across edits. It affects route scores and exported weights. Facts stay intact. Rollback restores the base projection and the final undo reinstalls the override. Bare `/install` and `/rollback` still address the frozen fleet route.

## Try a partial analogy

```text
ship | The chief navigator is appointed by the council. The chief navigator plans sea routes.
island | On the island, the elders choose the pathfinder. The pathfinder settles disputes.
Who on the island is like the chief navigator?
Why?
/gaps
```

The appointment matches. Duties diverge. A proposal from /gaps never enters memory on its own. The story index is also isolated. Try /story dog and inspect the noisy extractions.

## Export and replay

From this directory run ./run.sh and enter these lines.

```text
Who in a hospital is like a king?
/export maps.npz
/quit
```

Run `../../.venv/bin/python play.py maps.npz kingdom hospital governor`. The exported pair includes every role. The reader can recover chief physician without the facts, parser or search. Exports contain role names and weights for current nonempty live comparisons. They exclude conversation history and the built-in fleet route. Choose a new filename each time. The launcher sets the working directory here.

## What runs

- Ex15 seeds four worlds. Expedition starts tied. The controlled grammar accepts new names, listed predicates and selected ex27–30 passive and follow-up patterns. The ex35 group vocabulary supports appointment comparisons.
- Each role has incoming and outgoing predicate labels, a few synonym families and a two-step containment feature. Jaccard overlap follows the binary scoring result in ex33. Each feature counts once. Scores describe shared structure and have no probability calibration. Equal scores stay tied. `/ask` chooses the most balanced split of the tied leaders by recorded target features. If none separates them, it looks for an unrecorded source duty to ask about.
- Ex14 compiles the entire score matrix into attention heads on demand. Teaching clears the export list and invalidates base weights for the edited world. For indirect routes, /why shows which features survive every hop or flags a change of relation. /undo restores previous facts or adapter state. Each hop uses local evidence and can confuse roles with identical signatures. It does not solve a global assignment or certify an unobserved correspondence.
- The built-in fleet example composes two frozen ex23 projections. /install applies the saved ex31 rank-one update to the second leg. Ask “Who in a fleet is like a king?” before and after, then /rollback. Teaching a fleet world selects live comparison instead. A taught pack is independent of the frozen intermediate.
- The expanded story index uses ex25 extraction patterns. The larger search benchmarks, exhaustive question planner, shared adapter bank and square discovery remain separate experiments. This prototype uses their findings selectively.

Run `../../.venv/bin/python -m unittest -v` here for regression checks.

## Search across worlds and words

Role comparisons automatically search taught worlds. Try the rover example in example.txt. The rover and scout both guard something, and the scout and guide both help someone. The guide is an indirect candidate. Use /paths to inspect alternatives, /contenders to see their best scores and /why to inspect evidence. A world can appear once per route. Each extra hop multiplies strength by 0.85 in addition to the local overlap. Two half-strength links yield 0.2125. Repeated paths never add votes. /export saves individual projections. Replay of an individual projection gives the direct scores.

Use /index for coverage, /search dog for ten candidates, /search dog to tiger for up to three routes and /why for shared contexts on the strongest route. /story dog lists counts of distinct stories per relation. The vocabulary contains all 3,000 primer entries and 7,000 additional surface forms including names and inflections. The controlled sentence grammar uses /vocabulary. Story similarities can reflect common phrasing or extraction noise.

Both searches allow five hops and two expansions per node. Live search expands up to ten roles per world and 160 states overall. Story search follows up to sixteen outgoing neighbors per word and expands 180 states for discovery or 2,500 for a named destination. Pruning can miss routes.

To rebuild stories.json.gz, run python build_index.py here with NumPy, SciPy and samples/data00.json available at the repository root. It reads stories 2,000 through 99,999. Rank additional words by relation occurrence counts and require shared context. Compute cosine similarity over directed contexts with log counts and inverse document frequency across words. Adjacent words (before) receive one quarter weight. Low counts shrink scores by a factor of sqrt(count / (count + 5)) at each endpoint. Runtime uses the saved graph.

## Follow evidence and explore hypotheses

Paste these into the REPL.

```text
court | A king helps a pilot. A pilot helps a princess.
/walk court | king | helps | helps
/facts court
/walk @story | barber | in | in
/suggest dog on
/why
/contenders
```

The first walk displays king → pilot → princess. The two original facts remain in court. A walk takes a world, a starting noun and one or two exact forward predicates separated by pipes. Use the wording from /facts, including multiword names. Each reachable destination gets one witness, with at most ten displayed. Use /paths to repeat them. The special @story source follows extracted relations across the index. A route can cross passages and does not establish that the events happened together.

The suggestion command accepts a single indexed word followed by in, on, is, with or modifies. Each of its 16 closest positive sparse cosine neighbors votes once for each destination it has for that predicate. Previously observed destinations and the query word are excluded. Votes sum similarities. The separate popularity line counts distinct sources for each eligible destination. Use /why for voters and passage counts behind the first three candidates and /contenders for up to ten. Nothing is taught by either command.

For dog on, neighbors favor ground, hill, floor. Popularity favors ground, floor, table. These are hypotheses about possible text fragments. Some extractions end in adjectives or function words. The ex41 new-word sample favored popularity at ten in every evidence band.

The included votes.npz uses ex37's unshrunk sparse cosine. The existing /search graph keeps its reliability adjustment. After replacing stories.json.gz, rebuild votes.npz from poyaysis with `ex37/run.sh ../sota/build_votes.py`. SciPy is only needed during compilation. Run the tests from the repository root with `.venv/bin/python -m unittest discover -s poyaysis/sota`.

## Read and generate with the compiled grammar

Try changing one word between the first two sentences.

```text
/read the king helps the pilot who is guarded by the queen
/read the king helps the pilot and is guarded by the queen
/grammar chief n
/say king | help | pilot | guard | princess
/teach court | the king helps the pilot who guards the princess
/walk court | king | helps | guards
Who guards the princess?
/undo
```

With **who**, the queen guards the pilot. With **and**, she guards the king. The reader shows the directed facts without changing memory. The generator takes an alternating path of names and verb stems. It can describe the same path from either end.

> The king helps the pilot who guards the princess.
> The princess is guarded by the pilot who is helped by the king.

Use `/read` to preview a statement. Both `world | sentence` and `/teach world | sentence` use the same readers and save the resulting edges. One undo removes all new facts from that turn. If any sentence fails or needs clarification, the whole turn stays out of memory.

```text
/read Ishmael reports to Starbuck
sea | Ishmael reports to Starbuck. A dog barks at a cat. King helps pilot who warns queen.
Does Ishmael report to Starbuck?
Does a dog bark at a cat?
Who warns queen?
/facts sea
/undo
```

Use `Does a dog bark?` for a recorded intransitive bark. Ask about past facts with `Did a mason build a wall?` or `Did a mason design a tower?`. Present and past records stay distinct.

The [ex45 dictionary and templates](../ex45/NOTES.md) were compiled from 1,000 surface forms in controlled examples. The names are arbitrary labels, including story words that make odd participants. Use `/grammar` with a prefix to find names and see all 18 regular verb stems. Use bare names or put “the” before both participants. The [ex46 bindings](../ex46/NOTES.md) support up to six clauses with repeated “who” or repeated “and”. For one mixed pattern, use the clarification below. Negation and unknown names remain unsupported. The separate 10,000-word story index does not expand it.

## Ask what might happen next

```text
Bob saw Lily. Lily cried.
What might happen next?
/why
/next Bob saw Lily. Bob cried.
/next Anna saw Sam. Sam cried.
/next ? want ask hear come
/read the king helps the pilot who is guarded by the queen
/next
```

Enter the whole story on one line. A fresh line of prose replaces the previous
story. You can also ask immediately after a successful /read, /ccg or teaching
turn. Only teaching adds facts. A question mark after /next or its story
restricts the ranking to the listed base verbs.

SOTA uses its existing controlled grammar and also accepts a single name with
cry, laugh, smile, go, run, sleep, fall or stop in base, third-person singular
or past form for story readings. Repeat names to preserve identity. Pronouns
count as separate names. Joined clauses share a sentence number.

The first prediction loads the [ex55 table](../ex55/NOTES.md). Starting with
overall verb frequency, it updates the ranking with matching patterns of the
last one, two and three events. /why shows the normalized events, counts and
example story IDs. A frequency-only result means no matching pattern was found.
The guesses describe possible verbs, leaving the next actor and object open.

## Ask before choosing a reading

```text
/read king helps pilot who calls queen and guards princess
/contenders
/answer pilot
/why
/teach court | /selected
Who guards the princess?
/undo
```

The final clause can attach to the main clause or the relative clause. The reader asks who guards the princess. With “and is guarded by princess” it asks whom the princess guards. This extension covers one **who** followed by one **and**. Only an explicit teaching turn saves the resolved graph. Use `/answer unknown` to retain both readings or `/ask` to repeat the question.

## Narrow a role tie

```text
red | A rover guards a base.
blue | A scout guards a post. A scout helps a pilot. A guide guards a tower. A guide calls a captain.
Who in blue is like a rover?
/ask
/answer no
/contenders
/why
```

Both candidates guard something. Here the question asks whether you mean a member of the recorded “calls” group. Answering no leaves scout. The session records no denial. Asking the original comparison again starts from the same evidence. Scores remain unchanged. The question selector assumes equal weight among tied leaders and chooses the highest information gain, asking again if useful. A group with identical features needs new evidence.

## Inspect the grammar machinery

```text
/ccg Ishmael knows Starbuck
/ccg Ishmael reports to Starbuck
/why
/probe
/answer ahab
/answer report
/why
```

`/ccg` shows category reductions and the resulting triple. It uses [ex48's attention heads](../ex48/NOTES.md), a symbolic matcher and a small active fragment of the ex04 lexicon. Use two single-word names and an exact lexical form such as knows, follow, command or reports to. `/ccg` selects that reader explicitly and only previews the result. The shared reader also recognizes these forms automatically and normalizes predicates for the fact store, for example report to becomes reports to.

`/probe` starts [ex49's experimental language](../ex49/NOTES.md). The marker on “to” can change a name or an action. Choose what you intend the result to be. Answering Starbuck on the first question resolves the choice immediately. Ahab leads to a second question. These are simulated conventions. They have no effect on ordinary English or session facts.

For reproduction and limitations see [ex50](../ex50/NOTES.md). All three examples run with the usual Python and NumPy launcher.
