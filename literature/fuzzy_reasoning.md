# Can Whitman change its mind about the birds?

In [hypothesis 3](../poyaysis/HYPOTHESES.md#3-a-fuzzy-solver-can-keep-two-readings-alive-until-a-clue-settles-them), *she remembered the birds*
leaves open how she experienced them. She might even have heard and seen
them together. A useful first experiment can ask which sense a later
line foregrounds. That question lets us compare two readings without
assuming that only one experience happened.

## What the studies found

In [Lexical access during sentence comprehension: (Re)consideration of context effects](https://doi.org/10.1016/S0022-5371(79)90355-4),
Swinney (1979) asked listeners to decide whether a string on a screen was a word.
At the end of an ambiguous spoken word, listeners responded faster to
words related to either meaning, even when earlier context strongly
favored one. This is evidence of brief access to alternatives. It leaves
open how long a reader keeps two interpretations of a whole scene
available.

In [Thematic Roles Assigned along the Garden Path Linger](https://pubmed.ncbi.nlm.nih.gov/11368528/),
Christianson and colleagues (2001) studied sentences where a reader might initially take the deer as the
object of *hunted* before learning that the deer ran into the woods.
Parts of that first interpretation could survive the correction.
The finding concerns grammatical roles. A sensory clue in a poem can
favor a different reading while leaving the first entirely plausible.

[BERT Shows Garden Path Effects (2023)](https://aclanthology.org/2023.eacl-main.235/)
compared answers to comprehension questions after misleading sentences
and matched controls. Some models assigned the wrong semantic roles
even with the whole sentence available. The controls help isolate the
cost of the misleading opening. Answers from models trained for question
answering tell us little about when a generator changes its preference.

[We’re Afraid Language Models Aren’t Modeling Ambiguity (2023)](https://aclanthology.org/2023.emnlp-main.51/)
introduced AmbiEnt and distinguished readings by asking what else would follow from each.
Crowdworkers judged 32% of GPT-4’s generated disambiguations correct,
against 90% of the dataset’s reference disambiguations. A poor paraphrase
can fail that test even if the model recognizes the ambiguity. Separating
recognition from expression matters when the output is a poem.

In [Inherent Disagreements in Human Textual Inferences](https://aclanthology.org/Q19-1043/),
Pavlick and Kwiatkowski (2019) found that disagreement about textual inferences often persisted with
more ratings and varying amounts of context. Model uncertainty also
differed from the pattern of human disagreement. A group split evenly
between hearing and seeing could consist of confident readers who
disagree or readers who each find both plausible.

## Useful findings

- **Access and revision have different time courses.** Swinney observed early access to alternatives. Christianson and colleagues found that a later correction could leave traces of an earlier reading.
- **Disagreement can survive extra context.** Pavlick and Kwiatkowski found persistent variation among readers. A close vote across people offers limited evidence about uncertainty within one reader.

## Proposed Whitman tests

- **Check the clues with readers.** Collect separate plausibility ratings
  for hearing and seeing, then ask which sense stands out. Closed eyes
  might describe the act of remembering a vivid sight. Keep such cases
  visible and report how often readers decline to choose.
- **Measure the cost of a false start.** Give the same final clue after
  either a misleading phrase or a neutral phrase of similar length.
  Reverse the sensory direction. Record both scores after each token
  and the gap between conditions at the end of the next line.
- **Check what survives revision.** Score held continuations about a
  trill or a passing shadow without repeating clue words. Have readers
  judge the generated line blind to the clue. Report cases where the
  scores shift but the image stays fixed.
- **Make the weights earn their place.** Compare immediate commitment,
  equal weights and revised weights with the same readout. Require better
  recovery on fresh examples and no increase in confident choices on
  reader-confirmed neutral passages. Report abstentions alongside wins.
