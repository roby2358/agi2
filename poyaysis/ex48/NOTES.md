# Ex48 · Can a CCG grammar reveal its own abstractions?

**Three binary combinators are recoverable from structural examples. Their meaning is underdetermined.** The clearest case is “Ishmael reports to Starbuck.” If *to* passes Starbuck through unchanged, several different operations produce the same final triple. Giving the destination a visible tag separates them.

Run `./poyaysis/ex48/run.sh` from the repository root with the workspace venv. The four programs run in separate processes. [probe.py](probe.py) queries the ex04 reduction block. [discover.py](discover.py) sees the successful category triples without rule labels. The saved [rules](rules.json) and [heads](heads.npz) use no gradient updates. [test_rules.py](test_rules.py) compares fresh executions to ex04. [maps.py](maps.py) checks the commuting law. [meaning.py](meaning.py) tests interpretations against grounded sentences.

## What structure did we supply?

A grammatical fragment has an atomic category or a tree containing a result, direction and argument. We supply the trees, the left and right order and the result of each successful reduction. We group examples by their joint tree shapes, keeping slash directions. Positions whose labels vary together across a group become one variable. At inference a variable may bind an entire subtree. Occurrences of the same variable must agree.

For example, in one group the right input always matches the argument of the left input. The output always matches its result. Those two repeated columns give the two variables in forward application. Tree grouping already distinguishes the three shapes here. The experiment learns the equalities and output routing inside those shapes. It does not discover categories from sentences.

Probe every ordered pair of atoms and depth-one trees over AUX, WH, NEG and MOD. Use these as symbols with lexical flags off. Of 1,296 pairs, 96 reduce. The successful examples yield the following patterns, shown with variables renamed for readability.

| Operation | Left | Right | Output | Examples |
|---|---|---|---|---:|
| Forward application | `X/Y` | `Y` | `X` | 16 |
| Backward application | `Y` | `X\Y` | `X` | 16 |
| Forward composition | `X/Y` | `Y/Z` | `X/Z` | 64 |

## Compilation and transfer

The matcher selects a rule and checks equality symbolically. For each rule we compile a linear map copying the surviving subtrees from two seven-node inputs. Ex14 produces three attention heads of width eight, with ranks 3, 3 and 7. Each feature channel uses the same routing. Compare soft attention output against ex04's category vector before and after rounding. The heads implement the selected operation. They do not decide eligibility or learn a parsing schedule.

Hold out S, NP, N and PP entirely. Across their 1,296 ordered pairs, strict matching reproduced 96 reductions, rejected all 1,152 invalid pairs and missed 48 valid ones. Removing repeated-variable checks admitted 752 invalid pairs. The first miss was NP beside `S\N`. Ex04 allows N and NP to match. Supplying that compatibility in the matcher after inspection recovered all 144 reductions with no false accepts. This is a separate assisted result. The discovery alphabet contained no way to observe that convention.

Finally substitute compound categories for both variables of application and the two outer variables of composition. Ex04 and the frozen heads agreed on **1,620/1,620** distinct positive depth-two pairs (324 per application direction and 972 compositions). The maximum absolute error across all executed comparisons was below 4.2 × 10⁻⁹. These probes exercise structural reuse within the seven-node representation. The full parser also uses lexical flags, type raising and other operations outside this experiment.

## Where is F?

For a partial binary operation C, test the law

    F(C(a,b)) = C(F(a),F(b))

and separately ask whether both sides are defined on the same inputs. Extend an atomic map F recursively while preserving slashes. On the strict learned operations, every one of the 24 bijections between alphabets preserves both results and eligibility. One, two and three distinct paired atoms leave 6, 2 and 1 alternatives. The anchors here illustrate identifiability and carry no linguistic interpretation.

Collapsing all atoms to S still preserves 96/96 successful reductions but licenses 288 additional pairs. A positive-only test would miss that loss of contrast. These checks concern the recovered strict grammar, before adding ex04's compatibility convention.

## Can the syntax identify the semantic operation?

Take the learned category reductions and build a leftmost derivation with the ex04 lexical categories. Supply names as entity IDs, transitive verbs as functions taking object then subject, and *to* as identity. For each rule try four untyped alternatives, left or right application and composition in either order. Search all 64 assignments. The final parsed triples provide supervision. We compare outputs with ex04, not its internal choice of derivation.

“Ishmael knows Starbuck” fixes the two applications and leaves four choices for composition. “Ishmael reports to Starbuck” leaves three. **All three agree on 29/29 additional sentences**, including five more reports-to cases. The comparison uses three names, four held-out direct verbs and one prepositional construction. With identity I, applying I to a verb, composing I after the verb and composing the verb after I all give the verb.

Two independent interventions distinguish them.

- Give *to* the synthetic interpretation that wraps its object in a destination tag. Require the tag on Starbuck. Only left after right survives, and it preserves the tag on all five other reporting examples.
- Give the left operation “add one” and the right “double.” On 3 the two compositions produce 7 and 8. The remaining application fails on these inputs. Requiring 7 selects the same operation, which then agrees with twice the input plus one over 0 through 19.

Both interventions add information. Typed semantic constraints could also eliminate candidates. The original untagged sentences alone did not determine the interpretation. Here F can interpret a derivation compositionally once lexical meanings and the operation assignment are supplied. Categories alone cannot tell us whether a verb means help or fear.

The next useful test is to let the system choose a separating example itself. Can it recognize when every observed modifier acts like identity and request a case where the order matters?
