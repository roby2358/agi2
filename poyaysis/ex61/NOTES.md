# ex61 · Does token order explain recurring Fs?

## What we want to show

How much of the clustering in [ex59](../ex59/NOTES.md) depends on the order
of tokens in a story? Common tokens and shared embedding directions may
produce recurring projectors even when the sequence carries little structure.

## Method

- Replay ex59 on the same 500 stories. Freeze its BPE tokenizer, token
  vectors, passage offsets, search settings and similarity thresholds.
- After encoding, permute token IDs independently within each full story.
  Verify identical token counts per story. Never decode and retokenize.
  Sample the same positions. Individual windows can now have different
  counts. Repeat for ten recorded seeds.
- Build a fresh registry for each run. Compare the number of distinct
  clusters, support by rank, coverage of the top twelve, projector ranks
  and relative commutator errors. Count distinct stories as well as passages.
- Match the original twelve to each control set one to one by maximum
  total matrix cosine. Report individual similarities and the spread
  across seeds. Inspect which representatives persist.

## Results

**Shuffling nearly erased cross-story recurrence.** The intact replay
reproduced ex59's 101,026 tokens, 2,003 clusters and 49 cross-story
clusters. Seven shuffles produced one cross-story cluster each. Three
produced none. Every run yielded 4,000 Fs at the same 2,000 windows.

| Measure at cosine 0.90 | Intact | Shuffle mean | Shuffle range |
|---|---:|---:|---:|
| Clusters | 2,003 | 2,039.5 | 2,030–2,048 |
| Cross-story clusters | 49 | 0.7 | 0–1 |
| Windows in cross-story clusters | 121 | 1.4 | 0–2 |
| Stories contributing those windows | 114 | 1.4 | 0–2 |
| Windows covered by selected twelve | 40 | 12.5 | 11–13 |
| Stories covered by selected twelve | 40 | 4.4 | 3–5 |
| Rank-one candidates | 3,896 | 3,952.1 | 3,940–3,961 |
| Median relative commutator error | 0.182 | 0.181 | 0.179–0.182 |

The intact twelve had support from 11, 4, 4, 4, 3, then seven pairs of
stories. In the controls only the first slot ever exceeded one story.
Singleton ties favor early story IDs under ex59's selection rule. Two
lag settings can also put two representatives in the same window.

No intact representative matched a shuffled top-twelve representative
at 0.90. Even allowing reuse, the highest cosine was 0.845. This tests
persistence among the twelve selected for compilation. An intact F could
still occur lower in a shuffled registry.

| Intact rank | Mean assigned cosine | Range across seeds |
|---:|---:|---:|
| 1 | 0.688 | 0.522–0.845 |
| 2 | 0.624 | 0.406–0.773 |
| 3 | 0.585 | 0.514–0.685 |
| 4 | 0.548 | 0.340–0.731 |
| 5 | 0.608 | 0.405–0.697 |
| 6 | 0.645 | 0.516–0.756 |
| 7 | 0.572 | 0.278–0.748 |
| 8 | 0.630 | 0.530–0.740 |
| 9 | 0.549 | 0.322–0.803 |
| 10 | 0.602 | 0.300–0.699 |
| 11 | 0.588 | 0.409–0.721 |
| 12 | 0.585 | 0.425–0.696 |

## What recurred?

All eleven windows in the leading intact cluster began within the first
five token positions. Each included “there was a little girl named” or
“there was a little boy named”. The names included Lily, Lucy, Jack and
Timmy. The runner-up also contained four story openings. A repeated
storytelling formula is one concrete source of recurrence here.

The extractor found low-error projectors just as readily in scrambled
stories. **Recurrence across stories gave us information that local
intertwining error alone missed.** The same token inventory and frozen
embedding did very little to reproduce that recurrence.

Whole-story shuffling changes both the neighbors in each window and
their order. To isolate order within a passage, shuffle the tokens inside
each sampled window while keeping its exact inventory. The current
experiment leaves grammar, meaning and predictive usefulness open.

## Reproduction

Run `../../.venv/bin/python experiment.py` here with the local TinyStories
sample and ex59 dependencies. We rebuilt the 500-story tokenizer and
embedding once from intact text. Seeds 610–619 each started from the
original IDs. We checked sorted IDs within every story and the complete
sequence of story, offset and lag settings against the intact run.
[results.json](results.json) records the source rows, support, errors,
rank histograms and individual assignments for each seed.
