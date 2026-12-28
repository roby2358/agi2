# ex104 · Change the occurrence

**Hypothesis.** A context-dependent write will beat unchanged and exchanged writes even on unseen endings. Freeze ex100's previous-word update at 16×. Choose between ex102 and ex103 by assignment on every tenth construction poem (indices 0,10,…), rebuilding the vocabulary and spaces without those poems. Refit on the whole construction split.

[Poem](POEM.md) · [Protocol](../ex101/NOTES.md) · [Measurements](results.json)

## Construction

On 4,676 internal validation pairs ex102 scored 58.96% and ex103
58.92%. The two-assignment edge selected ex102. Use ex101 separately
as a control. For ending a b, sum the embeddings of successors of a b
in construction. Subtract the count times the mean successor of b,
divide by count plus eight, and add 16 times this vector to the final
occurrence of b before averaging the prefix. Missing pairs contribute
zero. Exchange writes within a pair to test specificity. This reverses
the write margin, so the unchanged control matters.

## Results across the series

| Representation | All 2,530 | Unseen 1,005 | Unseen without copies 699 | Same poem without copies 167 |
|---|---:|---:|---:|---:|
| ex101 association | 62.51% | 62.24% | 61.59% | 56.59% |
| ex102 joint | 58.52% | 55.97% | 52.86% | 55.99% |
| ex103 closure | 57.96% | 54.98% | 51.43% | 53.59% |
| ex104 joint + write | 63.54% | 58.06% | 55.44% | 61.38% |
| Joint + exchanged write | 49.90% | 52.29% | 49.14% | 50.60% |
| Association + write | 65.51% | 62.44% | 61.73% | 61.98% |
| Association + exchanged write | 54.57% | 57.86% | 57.58% | 54.79% |

The joint write gained 5.02 points overall (paired 95% interval
3.36–6.77). On unseen pairs without copies it gained 2.58 points
(0.00–5.02) over unchanged and 6.30 points (2.36–10.07) over exchanged.
The evidence for transfer over unchanged is marginal. Association gained
only one net assignment on those 699 pairs, with an interval of −2.09
to +2.58 points. The 16× setting came from exploration on this same
bank in ex100. These results need replication on fresh poems.

The contextual write contributed zero margin on all eight ambiguity
probes. The bridge and material tasks have no observed two-word ending
for the contextual write. Their stored geometry scores describe the
underlying static space.

## Applying the compressed relations directly

Exploratory assignment accuracy on the full bank, using the projected
readout in the shared protocol. Each column applies a different operation.

| Basis | Association | Next | Two steps | Shared successors | Change |
|---|---:|---:|---:|---:|---:|
| ex101 | 63.50% | 62.04% | 62.35% | 54.53% | 63.42% |
| ex102 | 61.21% | 57.49% | 57.77% | 49.39% | 54.01% |
| ex103 | 59.35% | 55.91% | 58.08% | 49.74% | 53.02% |

Association led on every operation despite the largest aggregate
intertwining error. A useful next test would weight errors by how much
they change the margin between plausible answers on construction poems,
then check transfer to wholly separate poems. Leave Whitman unchanged.
