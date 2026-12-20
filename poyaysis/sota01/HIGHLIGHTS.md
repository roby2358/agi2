# Poyaysis highlights

**We can discover a correspondence, compile it into attention weights, use it in a new conversation and revise it when the evidence changes.** The hardest question is how far the correspondence carries. A king and an alpha can both lead a group. When the alpha dies, who takes over?

That question ties together 50 experiments. Five results stand out.

- A reusable operation crossed domains with just two instructions. It answered all 21 questions that required a second hop in unfamiliar reporting hierarchies. [Ex01](../ex01/two-hop-linear-attention.md)
- A rank-one update changed the answer reached through two analogies. Removing it restored the original answers across the whole map. [Ex31](../ex31/NOTES.md)
- A search found the right configuration of maps in 60 out of 60 trials. A change invisible to the available evidence fooled it in all 60. [Ex36](../ex36/NOTES.md)
- Following recorded edges recovered all 281 two-step paths in a controlled test. A dense operator recovered 11. That difference shaped how SOTA answers questions. [Ex38](../ex38/NOTES.md)
- Three grammatical interpretations agreed on 29 sentences. The machine found a question that separated all three in a controlled language. [Ex49](../ex49/NOTES.md)

## How did SOTA learn to ask “Who guards the princess?”

> The king helps the pilot who calls the queen and guards the princess.

The king helps the pilot. The pilot calls the queen. Both readings agree so far. Only the last duty is disputed. **The reader can ask about that one edge while keeping everything else it understood.** Three lines of work came together in [Ex50](../ex50/NOTES.md).

| What the reader needs | Experiments that led there |
|---|---|
| Keep several readings alive | [Ex15](../ex15/NOTES.md) found that competing maps could agree on one answer. [Ex16](../ex16/NOTES.md) tracked the contenders as evidence changed. That gave us a reason to keep both possible guards in play. |
| Find the disputed participant | [Ex21](../ex21/NOTES.md) recovered who acted on whom when the sentence slots were supplied. [Ex27](../ex27/NOTES.md) and [Ex28](../ex28/NOTES.md) worked back toward the words. [Ex45](../ex45/NOTES.md) grounded the names and verbs, and [Ex46](../ex46/NOTES.md) learned which participant carries forward after *who* or *and*. |
| Choose a useful question | [Ex34](../ex34/NOTES.md) measured the cost of asking about irrelevant differences. [Ex36](../ex36/NOTES.md) showed how agreement could hide a wrong prediction. [Ex49](../ex49/NOTES.md) compared the answers each interpretation would give before asking. |

The crucial step in ex50 was to try attaching the final clause at **both** levels. We supplied those two alternatives. Across 120 combinations of names with two endings each, the reader recovered exactly the expected pair of graphs in **240/240 cases**. Change the ending to “and is guarded by the princess” and the question changes to *Whom does the princess guard?* The test checked whether the reader found the ambiguity. The speaker still supplies the intended meaning.

### Which experiment powers each command?

| Try in the REPL | How the capability developed |
|---|---|
| `/read`, `/say`, `/teach` | [Ex43](../ex43/NOTES.md) found reversible patterns. [Ex44](../ex44/NOTES.md) exposed false readings. [Ex45–47](../ex47/NOTES.md) turned grounded patterns into a reader and generator. [Ex50](../ex50/NOTES.md) added clarification for the mixed clause above. |
| `/ccg Ishmael reports to Starbuck` | [Ex04](../ex04/README.md) supplied the reference parser. [Ex14](../ex14/NOTES.md) supplied the attention compiler. [Ex48](../ex48/NOTES.md) recovered three reductions. [Ex50](../ex50/NOTES.md) reproduced the reference triples on 36/36 active examples. This is a separate reader from `/read`. |
| `/probe` | [Ex48](../ex48/NOTES.md) found three interpretations that ordinary examples could not distinguish. [Ex49](../ex49/NOTES.md) made the difference observable in a miniature language. Try answering Starbuck, then restart with `/probe` and answer Ahab. Only the second answer calls for another question. |
| `/ask`, `/answer` | [Ex16](../ex16/NOTES.md) tracked ties. [Ex49](../ex49/NOTES.md) scored possible replies by information gain. [Ex50](../ex50/NOTES.md) applied that score to recorded duties in the target world. Selecting a role leaves the facts unchanged. |
| `/walk`, `/suggest` | [Ex38](../ex38/NOTES.md) showed how decoding a vector could produce an unreachable destination. [Ex39](../ex39/NOTES.md) found a use for similarity in proposing missing links. [Ex41](../ex41/NOTES.md) tested scale and [Ex42](../ex42/NOTES.md) gave paths and hypotheses separate commands. |
| `/install`, `/rollback` | [Ex18](../ex18/NOTES.md) tested changing and withdrawing evidence. [Ex23](../ex23/NOTES.md) compiled a rank-one correction. [Ex31](../ex31/NOTES.md) located the projection that changes the downstream fleet answer. |

## What can travel from one world to another?

The first experiment searched examples of numerical and chronological order. The shortest successful program was **follow an edge, then follow another edge**. A fresh process loaded those two instructions and applied them to reporting relationships. Removing the program cost exactly the 21 indirect answers. The other 843 answers stayed the same. That control tells us precisely what transferred. [Ex01](../ex01/two-hop-linear-attention.md)

The early compilation work broadened the range of operations we could put into weights. We encoded [facts](../ex02/compiling-facts-into-transformer-weights.md), combined [grammar and associative memory](../ex04/README.md), and used [one grammar for parsing and generation](../ex06/README.md). An especially compact example played optimal tic-tac-toe for either side with 2,362 frozen parameters. [Ex07](../ex07/README.md)

Then we started asking whether the relationships themselves could reveal which things correspond. Imagine following *rules* from king to kingdom and then translating kingdom to corporation. Translating king to CEO first and following *runs* should land us at the same corporation. We call the map between the two worlds **F**. When the two routes agree, F preserves that relationship.

With three known pairs and corresponding relation labels, the solver recovered **99.97%** of top matches on exact graph copies. Rewiring just 5% of target destinations brought accuracy down to **8.45%**. That result motivated a smaller question we can ask about any analogy. *Which particular relationships survive?* [Ex08](../ex08/NOTES.md)

## What happens when the alpha dies?

We transferred a kingdom's succession rule into six fictional packs. The deputy took over in just **two of six**. Election, succession by a deputy and a vacancy were all consistent with the same visible starting facts. [Ex20](../ex20/NOTES.md)

A later experiment let the machine choose what to ask about. In six examples, knowing the leader's duties, appointing body or tenure gave zero information about succession. Knowing the procedure resolved all three familiar outcomes. In four new organizations the system abstained until the procedure was revealed, then answered three and left the unfamiliar lottery unresolved. [Ex35](../ex35/NOTES.md)

The same problem appears when we use analogies to grow a body of knowledge. A treasury and governor can suggest a missing treasurer. In clean worlds, one correct addition unlocked the next inference. With exceptions, the machine rejected all 1,460 forbidden facts that had visible warning signs and accepted all 642 whose exceptions were hidden. That's why SOTA's `/gaps` offers a question and leaves the fact store untouched. [Ex09](../ex09/NOTES.md) · [Ex11](../ex11/NOTES.md) · [Ex12](../ex12/NOTES.md)

## How much can we put into the weights?

Four width-eight attention heads executed a full-rank 32-dimensional map with zero gradient updates. A query could select between two maps that both preserved the tested relationships and disagreed on every answer. Choosing the intended map still required evidence. [Ex14](../ex14/NOTES.md)

The small trained transformers memorized every training translation and missed every clean held-out translation. Whether larger models or longer runs would discover a comparable operation remains open. [Ex13](../ex13/NOTES.md)

Once we had a map, we could change it in surprisingly specific ways.

| Operation | What we verified |
|---|---|
| Reuse and composition | With search disabled after restart, kingdom → pack → fleet agreed with independent kingdom → fleet discovery on all four roles. [Ex17](../ex17/NOTES.md) |
| Compile a LoRA | A rank-one adapter with 16 coefficients moved king's answer from alpha to wolf. The winning answers for the other roles stayed in place. [Ex23](../ex23/NOTES.md) |
| Locate the edit | Vocabulary and evidence identified the pack → fleet output projection. Swapping two outputs changed king's downstream answer from admiral to officer. The solver also detected a correction the frozen representation could never express. [Ex31](../ex31/NOTES.md) |
| Share updates | A shared basis missed two of 72 answers. Storing one exceptional update separately recovered every output vector in 206 storage slots versus 252 for independent adapters. The hybrid took about twice as long to run on this small batch. [Ex32](../ex32/NOTES.md) |

## How good is the conversation?

In a controlled dialogue the machine could agree on the person while remaining uncertain about the place. Three interpretations identified a steward as the governor's counterpart. They disagreed on whether the bay corresponded to the province or the decree. We can often answer one part of a question before resolving the whole analogy. [Ex15](../ex15/NOTES.md)

Later experiments recovered phrase groupings, aligned active and passive descriptions, and inferred what a shortened question carries forward. The passive rule handled an unseen verb. Moving “by guard” to the front broke all five positive cases. After restart, the compiled exchange reproduced all eleven reference outputs, including a mistaken identification of “chief king” with “king.” **Replay can preserve a mistake perfectly.** [Ex27](../ex27/NOTES.md) · [Ex28](../ex28/NOTES.md) · [Ex29](../ex29/NOTES.md) · [Ex30](../ex30/NOTES.md)

## Can grammar emerge from analogies?

Consider “the king helps the pilot” and “the pilot is helped by the king.” Both describe the same directed edge. If we can discover which parts move together and which parts trade places, we can read the event in either direction and generate both sentences from one graph.

We started with 1,000 distinct surface forms in controlled sentences. Four reusable patterns emerged. One snag was that *the pilot* could be a name in its own right. A second description of the same event often resolved the ambiguity, but unrestricted suffix matching also invented a verb *i* from *is*. [Ex43](../ex43/NOTES.md) · [Ex44](../ex44/NOTES.md)

Then we replaced every name and relation in the graphs with an opaque number. Across repeated examples with different partners, the learner recovered **1,001 participant labels and 18 verb stems**. The labels included compound names built from the same words. All 4,004 held-out descriptions mapped back to the correct graph. We supplied directed triples, clean repeated contexts and assumptions about how names and verb stems appear. [Ex45](../ex45/NOTES.md)

One word can change which participant carries forward.

> The king helps the pilot **who** is guarded by the queen.
> The king helps the pilot **and** is guarded by the queen.

In the first sentence the queen guards the pilot. In the second she guards the king. Two examples were enough to learn which participant each connector carries forward. With an iteration procedure supplied, the bindings worked on 1,200 controlled sentences containing two, three or five edges. The REPL uses them in `/read` and `/say`. [Ex46](../ex46/NOTES.md) · [Ex47](../ex47/NOTES.md)

## What did the grammar leave undecided?

We gave the learner 96 successful reductions from the earlier CCG parser. Given category trees grouped by shape, it discovered which positions must agree and which subtrees make up the result. We compiled forward application, backward application and forward composition into three attention heads. A symbolic matcher chooses the operation. [Ex48](../ex48/NOTES.md)

On a disjoint set of categories the reader recovered 96 of 144 valid reductions and rejected all 1,152 invalid pairs. The missing 48 required the original parser's convention that N and NP can match. Adding that convention recovered all 48. The heads also reproduced all 1,620 deeper positive examples.

The surprise came when we asked what the operations *mean*. **Three different interpretations agreed on every one of 29 held-out sentences.** In “Ishmael reports to Starbuck,” our interpretation of *to* simply passed its input through. That made the order of operations invisible.

We gave *to* an experimental meaning that could change *report* to *warn* and *Starbuck* to *Ahab*. The three interpretations now predicted three different events. Ishmael could warn Starbuck, report to Ahab or warn Ahab. The learner found 24 interventions among 126 that separated all three interpretations. It also recognized that none of the 29 ordinary sentences could help. We supplied the possible edits and simulated the speaker. The learner chose the question. [Ex49](../ex49/NOTES.md)

## Which question is worth asking?

A captain and a scientist both direct an expedition. Appointment puts the captain ahead. Command of the watch brings the scientist level. A denial can reverse the lead, and retracting evidence restores the previous ranking. Keeping the contenders lets us ask which observation would actually separate them. [Ex16](../ex16/NOTES.md)

Sometimes two competing interpretations lead to the same final answer. Spending a question to distinguish those two can waste the opportunity to resolve the decision. With a budget of two questions and 4,000 simulated cases, we measured that cost. [Ex34](../ex34/NOTES.md)

| Question policy | Correct winner sets | Wrong with confidence ≥ 0.8 |
|---|---:|---:|
| First missing fact | 2,607 | 57 |
| Random | 2,955 | 191 |
| Best immediate gain | 3,193 | 339 |
| Plan both questions | 3,266 | 275 |

Planning raised accuracy from 65.2% to 81.7% over first missing, while confident errors also rose. The planner knew the simulated reply probabilities. In live comparisons, `/ask` uses a simpler model. It treats tied leaders equally and asks about the recorded feature that most evenly divides them.

Suppose six candidates all guard something. Guarding alone tells us nothing about which one you mean. Their other duties can still separate them. Across 240 simulated choices with truthful replies and distinct duties, asking about the first available distinction took 678 questions. Choosing by information gain took 642. Both found every intended role. Identical records still require new evidence. [Ex50](../ex50/NOTES.md)

## Can a word vector tell us where a path leads?

Start with two facts. A king helps a pilot. The pilot helps a princess. We can reach the princess in two steps. We still have no evidence that the king helps her directly.

In a small test, we paired the starting roles of two four-role chains and followed the same number of steps in each. That recovered **12 of 12 withheld correspondences** across four transfers. Each role had a unique position. Real story words can lead to many places. [Ex37](../ex37/NOTES.md)

We tested 281 two-step paths where each step had a single destination. A 512-dimensional operator recovered 11 endpoints. Decoding the intermediate word and starting again recovered 13. Following the stored edges recovered all 281. The edges were available to all three methods. This measured how faithfully they preserved known paths. [Ex38](../ex38/NOTES.md)

Branching exposed a subtler problem. We followed the recorded edges from *cart* exactly, combined the destination vectors and asked which word was closest. **Forest won, even though no eligible path reached it.** SOTA's `/walk` keeps each reachable destination separate and shows a path to it.

## What changes at 10,000 words?

The current story index covers **10,000 surface forms from 98,000 stories**, including the original 3,000 primer entries. Every entry has a relation and at least one similarity link. The graph includes names, inflections and adjacent-word contexts. Two words can score well because stories often describe both as “big.” Use `/why` to see the evidence. [Index builder](build_index.py) · [Search](routes.py)

Coverage, retrieval and choosing the right answer have behaved quite differently.

- In the earlier 3,000-word story test, 2,714 words were connected. Only 10 of 22 hand-checked answers appeared in the top three. Reading the relevant passage recovered 17. Those figures belong to the earlier index. The newer missing-link tests below ask a different question. [Ex25](../ex25/NOTES.md)
- On synthetic 3,000-node graphs with shared labels, widening the search from three to ten candidates recovered 145 instead of 136 of 150 reference answers on small slices. Exact decisions on the full graphs fell from 81 to 76 out of 120. More routes brought more plausible rivals. [Ex26](../ex26/NOTES.md)
- For binary relations and injective maps, normalized geometric error and simple overlap gave the same ordering. The two scores are monotone transformations of each other under those assumptions. This gives us a reason to use the cheaper overlap score in SOTA. [Ex33](../ex33/NOTES.md)

At 10,000 words, storing the sparse context vectors took **8.4 MB**. The 512-dimensional vectors took **20.5 MB**. Both took about 0.6 ms per query in a batched retrieval test. We could afford to keep the individual contexts. [Ex41](../ex41/NOTES.md)

## Can neighbors predict a missing link?

We hid pairs of words in both directions across every relation before building the vectors. Then we asked the 16 nearest neighbors of each source word to vote for destinations they had seen with the requested relation. Each neighbor contributed its cosine similarity. For comparison, we also ranked destinations by how many distinct sources pointed to them. [Ex39](../ex39/NOTES.md)

On the same 750 held-out questions, how often did the hidden word appear?

| Vocabulary | First choice by vote | Top ten by vote | Top ten by popularity |
|---|---:|---:|---:|
| 3,000 | 111 | 267 | 191 |
| 10,000 | 108 | 246 | 192 |

Five answers entered the top ten as the vocabulary grew, while 26 fell out. *Drawings in journal* moved from 13th to 7th. *Arrived in forest* slipped from 3rd to 14th. On a separate sample of 1,500 questions about newly added words, **popularity beat neighbor voting in all three evidence bands**. These scores measure recovery of story fragments. Other completions can also make sense. [Ex41](../ex41/NOTES.md)

Can we trust a winner with twice the runner-up's score? On a separate 750-question validation set, only 27 suggestions had that much of a lead. The winner matched 14 hidden words. Popularity alone matched 13 on those same questions. That's why `/suggest` shows the votes and the popularity ranking side by side and leaves the scores uncalibrated. [Ex40](../ex40/NOTES.md) · [Ex42](../ex42/NOTES.md)

## The experiment that most changed how we interpret agreement

In ex22 we supplied four worlds and asked whether three sides of a square could complete the fourth. In ex36 the machine had to find the square among noisy partial maps. It discovered the planted square in every trial and recovered all 60 hidden outputs. Direct fitting recovered zero. [Ex22](../ex22/NOTES.md) · [Ex36](../ex36/NOTES.md)

Then we reflected one map across the plane containing the calibration examples. Picture a sheet of paper. Every point on the sheet stays exactly where it was. A point above the sheet moves below it.

**All 60 altered shortcuts passed the agreement check. All 60 hidden predictions failed.** Another example on the same sheet would leave the ambiguity intact. A single well-chosen observation off the sheet could expose it.

**An analogy can suggest a hypothesis beyond its grounding. It cannot, on its own, establish that hypothesis as true.** The kingdom gives us a reason to ask whether the deputy takes over when the alpha dies. To answer, we need evidence about how this pack chooses its next leader.

We now have a partial answer to the next question. When explanations agree on everything we have seen, the machine can search a supplied set of observations for one that would separate them. Finding such an observation in unrestricted conversation remains open.

## Try it in SOTA

Run `just chat` from `poyaysis/sota` or `./poyaysis/sota/run.sh` from the repository root. This example creates a chain of two partial analogies.

```text
red | A rover guards a base.
blue | A scout guards a post. A scout helps a pilot.
green | A guide helps a hiker.
Who in green is like a rover?
/paths
/why
```

The rover and scout share guarding. The scout and guide share helping. The route scores 0.5 × 0.85 × 0.5 = **0.2125**. The guide is an indirect candidate. We still have no evidence that the guide guards anything.

Try the distinction between following evidence and proposing a hypothesis. [Ex42](../ex42/NOTES.md)

```text
court | A king helps a pilot. A pilot helps a princess.
/walk court | king | helps | helps
/facts court
/suggest dog on
/why
/contenders
```

The walk shows king → pilot → princess. The court still has exactly two facts. The story neighbors suggest *ground*, *hill* and *floor*. Popularity puts *floor* second and *table* third. Use `/why` to see which neighbors backed each suggestion. None of those guesses enters memory.

Try a sentence with two plausible readings. [Ex50](../ex50/NOTES.md)

```text
/read king helps pilot who calls queen and guards princess
/answer pilot
/teach court | /selected
Who guards the princess?
```

The reader asks who guards the princess. Your answer selects the pilot. Only the teaching turn records that choice. Try `/ccg Ishmael reports to Starbuck` to see the compiled reductions and `/probe` to try the experimental language.

For a reversible edit, ask “Who in a fleet is like a king?” Repeat after `/install` and again after `/rollback`. To explore the story graph, try `/search dog to tiger` and `/why`. The [REPL guide](README.md) describes the supported language and search limits.
