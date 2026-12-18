# ex16 — Maintaining and navigating competing correspondences

**Status — Proposed.** Can a conversational machine keep several plausible analogies alive, explain why one leads, and ask a question whose answer could change its mind?

[Ex15](../ex15/NOTES.md) gave us a reason to try. Three maps agreed that the steward corresponded to the governor. One mapped the province to the bay. Two mapped the decree to the bay. The machine could identify the steward and still have too little evidence to say what the bay belonged to.

We want to preserve that distinction as evidence changes. A user should be able to ask which answer leads, what makes another a contender, and where a particular analogy stops working. Use the existing conversational interface and small explicit graphs. Leave persistent compilation of new attention heads for a later experiment.

## 1. Start with a contest we can follow by hand

Use fictional organizations. In the kingdom, a king rules a kingdom, appoints a governor and commands a guard. In the expedition, a captain and a scientist both direct the expedition. A coordinator corresponds to the governor and a watch corresponds to the guard. Establish those last two pairs as explicit anchors for this first diagnostic only. Anchor kingdom to expedition. Supply rules ↔ directs and identity for the other predicates. Withhold the king's counterpart.

Give leadership weight 2 and each other duty weight 1. These are illustrative design choices. Run equal weights as a control. Score the same three duties for both contenders throughout.

| Evidence added in order | Captain | Scientist | What changed |
|---|---:|---:|---|
| Both direct the expedition | 2/4 | 2/4 | Both have leadership evidence |
| The captain appoints the coordinator | 3/4 | 2/4 | One candidate pulls ahead |
| The scientist commands the watch | 3/4 | 3/4 | Different duties support the same score |
| The captain does not command the watch | 2/4 | 3/4 | Explicit counterevidence changes the lead |
| The scientist appoints the coordinator | 2/4 | 4/4 | All three duties now support the scientist |

These are expected scores for the proposed rule, pending execution. At the third turn the machine could say

> **Human** Who in the expedition is like a king?
> **Machine** The captain and the scientist are tied. Both direct the expedition. The captain appoints the coordinator. The scientist commands the watch.
> **Human** What would help you decide?
> **Machine** Does the captain command the watch?

Run both possible answers from a copy of this state. A yes moves the captain ahead. A no moves the scientist ahead. “I don't know” leaves the scores alone. Never assume that one person's authority excludes another's.

From the final row, retract the scientist’s appointment and the denial in reverse order. The scores should return to 3/4 each. Then retract the scientist’s command of the watch. The captain should lead again, 3/4 to 2/4. Check each step against a fresh calculation. Reorder the same facts and rename all roles. The final ranking should depend on the evidence.

## 2. Maintain the candidates

Start from [ex15's search and fit](../ex15/align.py). Its search keeps only maximum edge matches. That loses the runner-up in the second row. For tiny worlds enumerate feasible partial assignments, including suboptimal ones, and use exhaustive recomputation as the reference throughout.

1. Fix the source role, target world, query scope, allowed relation pairings and declared anchors. Enumerate each eligible target role as a possible answer. Use an injective partial node map and an injective partial verb map within each interpretation. Allow nodes to remain unmapped. Do not discard a candidate merely because one of its predictions is denied.
2. Give each interpretation a stable identifier based on its worlds and assignments. Store its fitted matrix F separately from its discrete assignments. Keep the mapped region, unanswered obligations, supporting and conflicting assertion IDs, dependencies, version and score history.
3. Group interpretations by the answer they would give. Display the strongest interpretation per answer and retain the alternatives behind it. Twenty near-duplicate maps for A must not drown out one good map for B. If a map cannot place the queried role, record the abstention.
4. Show the top three **distinct answers** plus all ties at the cutoff. Keep the full population available for revision. Later compare a bounded search with exhaustive search, measuring missed contenders and recovery after reversals.
5. On an assertion, denial, correction or retraction, update the underlying fact ledger. Reopen affected assignments, including newly possible ones. Refit affected maps and invalidate dependent paths and proposals. Compare incremental results with a rebuild after every turn. Retain the previous explanation so the user can ask what changed.

A correction supersedes a named assertion. If two live assertions conflict, expose the dispute and request clarification. Keep imagined answers and inferred facts out of the ledger.

## 3. Measure strength and scope separately

Before searching, freeze a set of source facts relevant to the question. Start with outgoing duties of the source role. Repeat with connected paths of length two. Give each fact a positive weight. Every candidate faces the same denominator, including facts it cannot map.

For a proposed correspondence, transport each source triple through the node and relation assignments. Classify the result using independently asserted target evidence.

| Target evidence | Contribution for weight w |
|---|---:|
| Matching assertion | +w |
| Explicit denial | −w |
| Missing endpoint, unknown predicate or unobserved fact | 0 |
| Both asserted and denied | 0 and flag a dispute |

Let P and N be total positive and negative weights, and W the total weight of the fixed source scope. Record

- **Strength** S = (P − N) / W, ranging from −1 to 1.
- **Coverage** C = (P + N) / W, the fraction resolved by undisputed evidence.
- **Margin** M = S(first) − S(second), when a runner-up exists.

For an empty scope abstain. Report unmapped and unknown facts separately. Do not let a candidate evade a denial by dropping an already established endpoint or verb pairing. Freeze established pairings within the trial. When endpoints are uncertain, show scores conditional on each interpretation and flag conclusions that change across them.

Repeat this calculation by relation family. A CEO might correspond closely to a king for delegation while having no evidence at all for imprisonment. An explicit prohibition is different again. A strong leadership score alone cannot license a dungeon prediction.

These scores are evidence summaries. A score of 0.90 does not mean a 90% chance of being right. Test whether higher scores predict more successful transfers before considering a probability interpretation.

## 4. Test what the geometry contributes

Fit F using ex08's regularized solver on the discovery edges and anchors. For each paired operation measure the normalized residual on a fixed evaluation region with projector P_D.

    r = ||(F T_A − T_B F) P_D||_F
        / (||F T_A P_D||_F + ||T_B F P_D||_F)

Use exp(−λr) as a candidate compatibility measure. Start with λ = 1. Report operator support, anchor error, mapped vector norms and decoded roles. Mark zero denominators, collapsed maps and unsupported operations as uninformative. Ex15 showed that a zero map can commute perfectly.

Split discovery, scoring and final test evidence before fitting. The hand calculation in section 1 tests bookkeeping only. For prediction trials, withhold whole relation instances and their inverses from search and fitting. Use separate observed validation edges to score the maps. Reveal final test labels only after ranking. In incomplete graphs evaluate geometry only where both operations are observed. Missing edges cannot serve as measured zeros.

Compare structural scores alone, geometric compatibility alone and a combined ranking that uses geometry to break structural ties when both candidates have comparable measured support. Report how often geometry can actually decide a tie. A null result here is informative.

## 5. Navigate the alternatives

For a question about a role, rank answers. For a question about a relationship, rank the transported claims themselves. Several maps may agree on the person and disagree on the consequence. Return the strongest supporting and opposing evidence for each claim, with the original sentences and turns.

Start with a provisional dialogue policy. If nobody has positive support, say what is missing. If the leader scores below 0.5, label the evidence weak. For a margin of 0.25 or less, show the contenders and seek a discriminating fact. Otherwise give the leading answer with its scope. Always expose an exact tie or live dispute. Treat thresholds as experimental settings and report sensitivity to them.

### Choose what to ask

Collect unknown target triples predicted by at least one surviving interpretation. For each question, simulate yes and no in temporary copies. Recompute the ranking, including any alternative map that becomes strongest. Prefer questions that separate plausible leaders under both answers.

For a first policy maximize the smaller of the two resulting top-two margins, giving priority to questions whose answers produce different winners. Count ties as zero margin. Skip questions that leave the ranking and margins unchanged. Break remaining ties deterministically. If the user cannot answer, suppress that question for the current evidence version. Compare against asking a random eligible question and asking for the first missing fact.

### Follow more than one path

After the two-world trials, add corporation, fleet and expedition. Compare a direct king → captain map with king → CEO → captain and king → admiral → captain. Require compatible intermediate roles and operations. Retain the supporting facts used along every route.

For routes with positive support on each leg, compare the product of leg strengths with the weakest leg as two ranking heuristics. Neither assumes calibrated probabilities. Start with simple paths of at most three hops. Reject cycles and never promote a transported claim into fresh evidence. Use the best route per answer, display other routes, and identify shared assertion IDs. Duplicating a path must leave the score unchanged.

## 6. Run order and controls

| Trial | Main observation |
|---|---|
| Hand-scored expedition | Reproduce every score, tie, reversal and retraction |
| Ex15 replay | Preserve the officer/cadet tie, duty swap, steward ambiguity and unknown versus denied distinction |
| Remove scaffolding | Remove diagnostic anchors, then verb pairings. Record which answers become underdetermined |
| Scope and exceptions | Test delegation and imprisonment separately with missing, positive and negative evidence |
| Active questions | Compare questions needed to resolve a contest under a fixed answer budget |
| Multiple routes | Add independent, overlapping, duplicated and cyclic routes. Check for artificial confidence |
| Held-out worlds | Rename roles, shuffle statements, vary missing facts and add distractors or symmetric roles |

Run graph trials on checked triples first. Then extend ex15's controlled English for the new verbs, denials, follow-ups and corrections. Replay the same cases through chat. Keep the existing prompts and add inspection commands for contenders, evidence and revision history. Include “Why is the scientist a contender?” and “What would change your mind?” as acceptance tests.

For generated trials start with 30 fixed seeds, paired across methods. Generate complete fictional worlds first, keep their truth tables outside the reasoner, and independently mask observations. Include shared duties, domain-specific exceptions and multiple valid answers. Evaluate against the set of valid answers. Do not label an unseen fact false simply because it was masked.

## 7. Decide what we learned

Record top-one accuracy, top-three recall, reciprocal rank, tie handling, coverage versus accuracy when abstaining, and held-out transfer success by score and margin. Report counts and uncertainty across worlds. Compare against ex15's maximum-match search, unweighted overlap and random ranking. Count questions to resolution, incorrect confident answers, missed reversals, search time and population size.

The minimum demonstration is a live conversation where a runner-up survives, overtakes the leader for an identifiable reason, and falls back when that evidence is withdrawn. Every revision must agree with exhaustive replay. A duplicated route must never strengthen a claim. A missing fact must remain distinguishable from a denial.

The stronger research claim requires held-out evidence. Do high-scoring analogies make better predictions? Does asking about disagreements help more than asking at random? Does geometric compatibility add anything beyond counting matched edges? Report these outcomes separately.

Save fixtures, splits, seeds, candidate histories, matrices, evidence dependencies, simulated question branches, transcripts and paired control results. Record procedures, unexpected behavior and observations in NOTES.md after running.

## Follow-up questions

- Can repeated successful transfers reveal which duties deserve more weight in a particular context?
- Can a group of analogies agree strongly enough on a shared abstraction to suggest a new relation worth investigating?
- When two contenders explain different parts of the same role, should the machine split the role into two abstractions?
- Which correspondences are stable enough to compile into persistent attention heads, and which evidence should trigger their revision?
