# ex41 · Ten thousand words

From poyaysis run these commands separately.

```sh
ex37/run.sh ../ex41/scale.py
ex37/run.sh ../ex41/replay.py
ex37/run.sh replay.py ../ex41/model.npz
```

The first command writes local masked.npz (sparse contexts after withholding) and model.npz (full vocabulary, graph, probes and dense readout). Independent processes recovered the 246 top-ten hits from the masked matrix with the deterministic ex39 split, and the full graph path and chain results. Keep the full model out of missing-link prediction. No updates by gradient.

## Fixed questions

Keep the same shard, word boundaries, ex39 masks and 16-neighbor rule. Add the new-word masks only for pairs outside the original vocabulary. Compare the final 150 sources per predicate in identical order. Each result allows all words in its own vocabulary to compete.

| Vocabulary | Suggested /750 | First | Top ten | Degree top ten | Displaced top ten | Twice-runner-up hits / selected | ms/probe |
|---|---:|---:|---:|---:|---:|---:|---:|
|3,000|749|111|267|191|128|11/32|0.46|
|10,000|742|108|246|192|114|12/33|1.32|

Timings are illustrative batch averages including graph assembly and ranking. Five links entered the top ten and 26 fell out. Drawings in journal moved from rank 13 to 7, arrived in forest from 3 to 14. At rank one there were 12 gains and 15 losses. Changing contexts, inverse frequencies, voters and eligible answers together prevents assigning causation to any one of them.

## New sources

Sample 300 per predicate from the additional vocabulary using seed 40. Count remaining directed contexts after removing pairs. The shuffled-row sampling favors sources with many destinations. This is a probe sample, not a census.

| Contexts | Queries | Suggested | First | Top ten | Degree top ten |
|---|---:|---:|---:|---:|---:|
|0–5|159|99|11|25|34|
|6–20|387|297|33|81|113|
|21+|954|831|70|220|298|

For new sources degree won at ten in every band. Show that baseline beside hypotheses. Avoid treating analogy scores as truth.

## Full graph reconstruction

The 525,050 rows support all 10,000 words. Repeat ex37 on the original probes. Sparse vectors used 8,440,804 bytes and recovered 15/20 example pairs in the top ten. Retrieval took 0.61 ms per query. The 32/128/512 sketches used 1.28/5.12/20.48 MB and retained 170/583/999 of 1,600 sparse neighbor slots. Pair hits were 4/8/13. The 512 sketch took 0.60 ms. Sparse wins on storage over 512 here.

Exact traversal retained all 41 paths, though new branches need not be unique. Dense one-hop hits were 0/1/3 and two-hop hits 0/0/4. A correct second readout does not imply a correct first one. The synchronized synthetic chains again recovered 12/12 withheld roles at each dimension, direct similarity 1/2/4, shuffled and zero maps 0 throughout. Maximum residuals were below 0.000001 for aligned and zero maps versus 3.159/2.697/2.673 shuffled. Scaling the surrounding vocabulary leaves these small local operators easy. It does not demonstrate alignment of whole vocabularies.
