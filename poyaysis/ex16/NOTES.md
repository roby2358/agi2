# Ex16 — Who is still in contention?

Run `sh poyaysis/ex16/run.sh` to reproduce results.json. Add `--chat` for the controlled expedition trial or redirect example.txt into it. The trial has the three duties and anchors from EXPERIMENT.md. Use /contenders, /evidence, /ask and /undo. This is a dedicated dialogue for the diagnostic, with ex15's search and ex08's solver used as experimental controls. General ex15 queries remain in ex15.

## Revision

Both candidates direct the expedition. That duty is worth two of four points. Appointment puts the captain up 3–2. Command brings the scientist level. Asked whether the captain commands the watch, a no changed the score to 2–3. A yes would instead give 4–3. Undoing the denial then the scientist's command restored 3–2. Denial increases coverage while reducing strength. The scores are signed fractions of the fixed scope.

We indexed every duty by the maps that depend on it. Each correction or withdrawal rescored those rows and compared every score with a full recomputation. The population is fixed per trial. Indexing covered two anchored interpretations, 14 after dropping the two diagnostic anchors, and 476 after freeing verb assignments too, including partial assignments. The equal-weight run made leadership worth one third. Ex15 search confirmed the two-way tie on positive edges. Its original 34 question records and 30 clauses also passed a separate rerun. A second hop broke a one-hop tie when only one subdivision had a recorded parent.

Duplicate assertions were neutral, disputes received zero credit and a correction replaced its earlier vote. Synthetic direct and indirect paths scored .65, .765 and .72 by product. Duplicating routes and adding a back edge left the route set unchanged. We retained overlapping evidence IDs and used no vote accumulation. Delegation and imprisonment were tested separately under missing, asserted and denied evidence.

## Questions

Across 30 seeds, reveal two random duties out of six, ask up to four more and stop when the margin exceeds .25. Compare the entire winner set with the fully revealed set. The proposed policy prefers a winner change between yes and no branches and maximizes the smaller resulting margin.

| Policy | Mean questions | Correct sets |
|---|---:|---:|
| Disagreement | 2.07 | 20/30 |
| Random | 2.20 | 21/30 |
| First missing | 2.10 | 18/30 |

A question can move the lead dramatically without resolving the remaining uncertainty. This policy did not establish an accuracy benefit. The stopping margin deserves a separate test.

## Predicting an unseen duty

Each seed permutes four candidates with preservation rates .90, .65, .40 and .15. Fit a matrix on a five-node labelled discovery star and its inverse operators with one anchor. All permutations decoded correctly. Score four separate validation operations per candidate on the root column. An altered duty either replaces the expected endpoint or adds another endpoint. Draw a fresh binary test duty per candidate. Several or no candidates may pass. Randomized input order breaks ties. No test duty enters ranking.

| Ranking | Top one ± standard error | Any hit in first three | MRR | Top ties |
|---|---:|---:|---:|---:|
| Input order | .53 ± .09 | .90 | .725 | all |
| Expected edge present | .70 ± .09 | .97 | .831 | 17 |
| Exact endpoint set | .80 ± .07 | .97 | .886 | 10 |
| Mean exp(−normalized residual) | .83 ± .07 | 1 | .906 | 6 |
| Edge count then geometry | .83 ± .07 | .97 | .897 | 6 |

The geometric score picked four more successes than presence counting. Exact endpoint matching recovered three of those four **in aggregate**. The extra endpoint construction rewards sensitivity to surplus edges. This small trial gives little reason to prefer geometry over a carefully chosen discrete baseline. None of these scores is calibrated. The geometric trial uses complete validation observations and a separate population from the reversible dialogue. Larger incomplete graphs, dynamic candidate generation, bounded search and threshold calibration remain untested.
