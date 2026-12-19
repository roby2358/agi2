# Abstraction Through Removal

## What makes a document different from a ward?

Remove one relationship from our model of a hospital and the model can
no longer tell a document, a ward and the hospital itself apart. Every
one of those things is still present. What changed was the evidence the
model could use to distinguish them.

The question for this paper is whether we can locate that evidence
systematically. Which relationships let us tell two things apart? Which
can substitute for one another? Which distinctions matter for a particular
question?

## The observation that prompted the paper

[Experiment 57](../poyaysis/ex57/NOTES.md) built a shared role system from
a kingdom, a corporation and a school. We applied it to a synthetic hospital
with five chief physicians, five wards and five sets of protocols. We hid
the hospital’s entire *issues* relation to ask what a physician issues.

The model groups things by their outgoing actions and the kinds of things
those actions reach. Follow *belongs to* from a document and you reach a
ward. Follow it again and you reach the hospital. The hospital has no
outgoing *belongs to* edge. The model can distinguish all three positions
along this chain.

We removed *belongs to* from every world and rebuilt the abstraction.
The three positions now have identical outgoing behavior. The model still
predicts that a physician issues something, but the answer admits six
additional candidates.

| Measurement | With *belongs to* | Without *belongs to* |
|---|---:|---:|
| Shared roles | 5 | 3 |
| Hospital entities | 17 | 17 |
| Candidates for what a physician issues | 5 | 11 |
| Intertwining residual on retained actions | 0 | 0 |

The smaller model groups the hospital, all five wards and all five
documents together. Each model satisfies its own equations exactly.
The task supplies a separate test of usefulness. Can the answer exclude
wards and the hospital? Only the five-role model passes.
[Recorded measurements](../poyaysis/ex57/results.json)

This result depends on which observations we allow. A ward has an incoming
*manages* edge. An organization has an incoming *leads* edge. A model that
also uses incoming edges has other ways to distinguish them.

## Two ways to study what disappears

**Hold the abstraction fixed.** Ask which differences already disappear
under its map F. Two physicians project to the same manager role. All
120 one-to-one assignments of five physicians to five documents yield the
same projected *issues* relation. The original abstraction already loses
individual identity.

**Change the available relationships.** Rebuild the map and ask which
additional differences disappear. Removing *belongs to* loses the
distinction between a ward and a document. That distinction mattered even
when the question concerned a different action, *issues*.

## Mathematical account

For a linear projection F, two representatives have the same image exactly
when their difference lies in its kernel.

$$
F(x)=F(y) \quad\Longleftrightarrow\quad x-y\in\ker F.
$$

If $FT^r=S^rF$, then $Fx=0$ implies $FT^rx=S^r0=0$. Each retained
transformation keeps the kernel invariant. Conversely this invariance
makes the induced action on the image independent of the representative.

In the hospital, let $p_1,p_2$ be physicians and $d_1,d_2$ their documents.
The five-role map sends both $p_1-p_2$ and $d_1-d_2$ to zero. The three-role
map also sends $d_1-w_1$ to zero, where $w_1$ is a ward. Its kernel grows
from dimension 12 to 14 on the same 17-dimensional space.

In this example the smaller partition merges whole classes of the larger
one. Write $F_3=QF_5$, where Q merges the three target roles. Then
$\ker F_5\subseteq\ker F_3$. Check this nesting before using kernel growth
to describe other experiments. Two independently fitted maps can change
which differences they erase even when their ranks agree.

## Proposed ex58 · Which relationships carry a distinction?

Start with ex57 and enumerate subsets of the three visible relation
families. Keep hospital *issues* hidden throughout. Refit from the same
donor domains for every subset. Record when representatives disagree on
the action to transfer. An undefined prediction deserves its own outcome.

- Track each pair of entities that starts in separate classes and ends
  together. List the smallest sets of removals that merge each pair.
- Measure how many candidates survive each question and which wrong kinds
  enter the answer. Report missing answers separately.
- Compare single removals with joint removals. Two relationships may each
  suffice to preserve a distinction that disappears when both are removed.
- Repeat with incoming edges available. Test whether alternative evidence
  restores the ward–document distinction.
- Use shuffled vertex IDs to check invariance and independent graph
  structures to test how far the observations generalize.

Ex57 supplies one measured removal. The systematic comparisons above are
proposed work. The [companion paper](../semantic_intertwiner_a_definition_of_abstraction/NOTES.md)
develops the common abstraction and its use in transfer.
