# Ex24 — General search through a large collection of interconnected semantic spaces

**Priority 90 · searchscale-kfm3 · Completed. See [results and limitations](NOTES.md).**

A user describes a new expedition. Its leader has left, and nobody has said how a replacement is chosen. Which other worlds are relevant? A fleet resembles the expedition in command structure. An elected council resembles it in how vacancies are filled. Can the machine find both, explain their disagreement and ask which procedure applies?

## How big should we start?

Start at **1,000 distinct words** for debugging and use **3,000** as the first target. Count word forms, senses, graph nodes, assertions and inter-space links separately. A word like *head* may belong to several worlds and carry different senses.

Run `python3 poyaysis/ex24/pilot.py` to repeat the CPU probe. [Recorded measurements](pilot.json) use seed 24 and 100 queries per size.

| Word labels | Spaces | Local edges | Median | 95th percentile | Mean other spaces reached |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 50 | 4,000 | 1.51 ms | 2.34 ms | 31.97 of 49 |
| 3,000 | 150 | 12,000 | 1.98 ms | 3.18 ms | 47.68 of 149 |

The pilot assigns shuffled primer words to synthetic roles in groups of 20. Each group is a noisy copy of one template with four predicates. A ring and random shortcuts connect groups. Best-first search multiplies Jaccard similarities of incoming predicate sets along paths of up to three hops. It expands at most three distinct roles per space. No word meaning is inferred from its spelling.

This sizes candidate retrieval only. It omits parsing, map fitting, evidence tracking and compilation. The bound on hops and contenders limits work and sacrifices reach. Peak traced Python allocations were about 1.6 MB at 3,000 labels, measured separately from timing. That excludes the interpreter and native libraries. Do not extrapolate it to the whole system.

## The search experiment

1. **Build a small reference.** Use 6–10 worlds where every simple route within the hop limit can be checked. Plant several valid answers, a plausible wrong answer, a hidden exception and a case with no answer. Save the complete facts before masking. Withhold each test claim and its inverse from all discovery routes.
2. **Find the worlds.** Index directed relationships, neighboring roles and previously supported correspondences. Let retrieval nominate source worlds without being given the correct one. Compare with random retrieval, matching the nearest world alone and searching with the correct source supplied.
3. **Fit locally.** Use ex16 to rank partial interpretations in shortlisted neighborhoods. Reserve dense intertwiner fits for these small regions. Keep competing paths to the same conclusion if their supporting evidence differs. Track assertion IDs so cycles and duplicate routes cannot add votes.
4. **Spend a search budget.** Compare one, three and six hops, then allow the frontier to expand when the leading answers are close. Vary retained candidates independently. Compare product and weakest-link scoring. Record the first point at which a correct answer was pruned. A timeout means the search is incomplete.
5. **Scale independently.** At 1,000 and 3,000 words vary neighborhood size, overlap, ambiguity, link density and noise. Include disconnected components. Use at least 30 paired seeds and break results down by shortest valid path length. Keep ties and unreachable targets in the report.
6. **Ground the vocabulary.** Repeat on facts extracted from or written for actual passages. Start with a hand-checked sample of the Jack and Jane primer. Report how many words have usable evidence, how many have multiple senses and how often parsing changes the answer. Keep these results separate from synthetic labels.
7. **Revise and compile.** Ask a question that distinguishes the leading explanations. Add, deny and retract an answer. Compare incremental updates with a fresh search. Compile a frequently reused route and replay it after a restart. Verify that a correction invalidates the right artifact.

## What would justify going larger?

Report candidate recall, final top-one and top-three accuracy, abstention, confident errors, independent supporting sources, search time, memory and compilation cost. Separate time spent retrieving, fitting and explaining. Save a successful trace and a trace where the right path was lost.

Use two provisional targets at 3,000 words. Recover at least 95% of the valid top-three answers found by exhaustive search on tractable slices and keep the 95th percentile of end-to-end query latency under one second on the test machine. Also compare against held-out truth, since exhaustive search can itself be wrong. If recall falls, find where pruning lost the answer before raising the word count. If the targets hold, try 10,000 words.
