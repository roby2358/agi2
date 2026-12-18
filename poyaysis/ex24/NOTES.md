# Ex24 — What scales when we search by analogy?

**3,000 nodes fit comfortably. The harder problems are retrieving the right evidence and giving the words meaning.** With six hops and three contenders per space, the right answer appeared among the first three in 110 of 120 supported cases. The exact set of leaders was correct in 80. A simple direct comparison got 97.

## Try the compiled artifacts

From the repository root run `.venv/bin/python poyaysis/ex24/replay.py`. It uses NumPy and ex14's frozen forward pass. It never imports the graph search, SciPy or training code. Run `sh poyaysis/ex24/run.sh` to regenerate the experiments and both bundles. The older pilot is separate.

The first replay uses the 3,000-node world from seed zero. Two donors support different valid outcomes. A six-step route favors appointment at .482 and a three-step route favors inheritance at .463. Their first two steps overlap. A question asks about the appointment source. Denying that source changes the leader to inheritance. Withdrawing the denial restores appointment. Asking at the distractor address produces no signal.

[The compiled route](results/route.json) is a diagonal operator over six terminal observations. Search supplies the strongest path score for each. The payload supplies current signed evidence, and the controller names the actions. Duplicate paths cannot manufacture more evidence. The full search and compiled updates agree on all coordinates. A changed graph edge would require invalidation or recompilation. The replay measures execution of an already selected question, not fresh discovery.

The second replay addresses the bag exercise below. Two small [bundles of attention heads](results/) preserve their weights, examples and test inputs. No gradients or model training were used.

## Search design

Each seed generates worlds of 20 roles. Every role has six directed duties pointing to its world anchor. We permute labels from the primer, corrupt duties independently at 12%, connect worlds by a ring and shortcuts, and leave one isolated. Thus 3,000 labels give 150 worlds, 150 additional anchors and 18,000 duty assertions. The graphs share an underlying template and a relation dictionary. Names such as *mixed* and *snail* are arbitrary identifiers here.

The index retrieves adjacent roles sharing at least one observable duty. The ex16 scorer gives one vote per matched duty and counts missing support as zero. We explore the strongest paths first, keep up to three distinct roles per space, prohibit repeated worlds and rank terminal claims by maximum path product. Competing sources retain distinct IDs. A repeated endpoint is pruned even if reached through different worlds. We reconstruct the matched predicates and fit ex08 two-coordinate maps on up to three final paths as a consistency check. These local fits do not select the ranking.

The query role has no outcome in the search index. For each of 30 seeds, the same search supports seven separately scored evidence sets. Near, middle and far plant a corresponding donor at one, three or up to six steps. A fourth case has two valid outcomes. Four competing actions are attached to other roles. The other three cases test a hidden exception, a disconnected witness and no evidence. The paired cases in a seed are correlated. The scripts regenerate every fixture from its seed and condition.

## What changed the answer?

| Method | Exact sets, 1,000 labels | Exact sets, 3,000 labels |
|---|---:|---:|
| Random donor order | 18 | 16 |
| One hop | 30 | 28 |
| Three hops | 55 | 53 |
| Six hops, one contender | 85 | 72 |
| Six hops, three contenders | 87 | 80 |
| Six hops, six contenders | 86 | 79 |
| Extend close three-hop results to six hops | 80 | 76 |
| Weakest link in place of product | 101 | 87 |
| Compare all supplied donors directly | 96 | 97 |
| Oracle source IDs | 120 | 120 |

Each column has 120 supported cases. Exact requires a matching winner set including ties. Top-three counts at least one correct outcome among three entries, with alphabetical tie breaking at the cutoff. In the 3,000-node trials the product search recovered 59 of the 60 genuine sources in the two-answer cases but returned the correct tie only five times. The weakest-link rule returned it 12 times. Small differences in path length can obscure agreement about which candidates deserve consideration.

The direct control has access to every terminal donor and a shared predicate vocabulary. In this setting the longer path can introduce avoidable errors. At 3,000 labels, product search got 28/30 one-step cases, 25/30 three-step cases, 6/6 five-step cases and 16/24 six-step cases. [Seed 0](results/traces.json) reached the correct six-hop donor. Seed 3 dropped the correct role at the beam cutoff in world 25.

With only 65% relation overlap, the 3,000-label score fell to 66/120. At 30% corruption it fell to 39. Duplicate role templates yielded 28. Removing shortcuts gave 75. Halving local width while doubling the number of worlds gave 76. These are separate generated conditions. Changing topology also changes some sampled donor locations.

The product search abstained on all disconnected and empty cases at both scales. It missed every hidden exception. That case deliberately places the correct outcome outside the supplied proposals, so ranking alone cannot solve it. A system needs independent evidence or a reason to abstain.

## Accuracy and latency gates

The [eight-world ring](results/reference.json) initially looked encouraging. Explicit enumeration found 148 valid top-three answers, 148 survived a beam of three and 145 survived a beam of one. That justified a preliminary 10,000-node stress run. A second, stricter comparison changed the conclusion.

For each large supported case we induced a small graph containing the shortest paths to the valid witnesses plus neighboring or distractor worlds. The reference algorithm keeps the best product **for each role and visited-world set**. Lower-scoring prefixes with identical state cannot improve a continuation. This gives the exhaustive maximum without enumerating every equivalent prefix. Slice selection knows the witnesses, so these tests isolate pruning loss and cannot establish full-world recall.

| Labels | Valid reference answers retained at width 3 | Width 6 | Width 20 |
|---|---:|---:|---:|
| 1,000 | 139/150 | 143/150 | 150/150 |
| 3,000 | 132/149 | 140/149 | 149/149 |

The default retained **88.6%** at 3,000 labels, below the 95% target. Width six reached 94.0%. Width 20 covered all reference answers on these slices. It still collapses alternative paths to the same role. Test that tradeoff on bigger graphs before scaling further.

| Labels | Median query | 95th percentile | Peak traced Python allocations |
|---|---:|---:|---:|
| 1,000 | 25.5 ms | 32.7 ms | 3.18 MB |
| 3,000 | 77.7 ms | 97.8 ms | 10.23 MB |
| 10,000 | 196.6 ms | 225.3 ms | Unmeasured |

Timing covers a cold far query per seed after index construction, including ranking, evidence and the local fits. It excludes language parsing and compilation. Mean construction at 3,000 labels was 20.4 ms. Memory was measured separately on seed 1 and excludes native arrays and the interpreter. The stress run adds 7,000 synthetic IDs and got 77/120 exact sets. Replaying a selected six-input head took about 0.018 ms per call over 500 calls. It answers a much narrower question than a fresh search.

## Reading the primer

The primer really has 3,000 distinct lowercase words. Four controlled extractors recovered 1,856 usable passages. The first passage of each form was hand checked. A direct rule for each frame extracted the expected first answer in all 1,856. Only **58 distinct words** were endpoints in these graphs, all already in the 1,000 most frequent words. Thirty played more than one relation type. That is a count of uses, not a count of distinct meanings. We did not annotate word senses. Much of the remaining vocabulary appears in spelling exercises.

For a transfer test, take the first half as donors and hide the first answers in the second half. Retrieve a passage sharing a noun, excluding donors whose answer is in the query. Match sets of directed role signatures, then find the target role resembling the donor's answer. The parser supplies relation labels and a marker for the question, with no grammatical induction.

The local method solved 655/928 questions. All 273 bag cases were ambiguous. When stones are in a purple bag and balls in a gray one, both colors are objects of the same relation. Marking which color is adjacent to the requested item gives each a different role. With that one change the method solved all 928. The frames repeat across the split, so this shows transfer within known constructions.

The bag compiler infers a two-slot address correspondence from donor examples. The controller finds the requested item, then a frozen attention head retrieves the associated color. Both orders of 273 test pairs and one new pair passed after loading the weights in another process. Duplicate item names trigger abstention. The controller still supplies a parsed pair and a query. There is no evidence here for general comprehension of 3,000 words.

## What to try next

Improve the number of meaningfully connected words and test held-out constructions. Compare direct and multi-hop search where relation dictionaries differ between worlds. Keep the cheap direct control. The [per-case results](results/), including failed trials, are the reference for those comparisons.
