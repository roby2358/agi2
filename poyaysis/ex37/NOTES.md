# ex37 · What survives compilation?

From poyaysis run `ex37/run.sh experiment.py` then `ex37/run.sh replay.py`. The wrapper uses the workspace venv and uv for SciPy if needed. The first command writes a regenerable local model.npz with vocabulary, edges, probes, codes and the 512-dimensional operator. The second independently loaded it and reproduced 10 and 2 hits, checked exact reachability and decoded pilot then princess. No training.

The first 3,000 words of the SOTA shard have 411,945 internal rows and all have support. Build unit vectors over directed (predicate, other word) contexts with log passage count and inverse document frequency, discounting adjacency by 0.25. Project each feature into eight signed buckets using seed 37 and normalize. Compare cosine top tens for 160 seeded queries against sparse cosine, and check 20 hand-picked related pairs (dog → cat, etc.) in the top ten. These are descriptive probes, with no pair labels supplied to the compiler. The stories can mention both words.

| Representation | Shared slots / 1,600 | Pairs / 20 | Vector bytes | ms/query | One / 41 | Two / 41 |
|---|---:|---:|---:|---:|---:|---:|
| sparse |1600|15|6603124|0.266|41|41|
|32|193|5|384000|0.137|0|0|
|128|549|9|1536000|0.136|0|0|
|512|964|13|6144000|0.153|10|2|

Single-run batched retrieval timings include sorting. The sparse path baseline uses exact adjacency. The dense operator costs another 4d² bytes. For code matrix Z with words as rows and directed adjacency T (targets by sources), compile ZᵀTZ (ZᵀZ)⁺. Apply once or twice without intermediate decoding, then choose the highest dot product. Test all non-returning two-step 'in' paths with a unique successor at both steps. This tests storage of supplied edges, never prediction of missing facts. Even exact recovery of barber → town → distance would establish only a path through extracted text. The separate three-role helps fixture stores king → pilot and pilot → princess only.

## Withheld alignments

Use four separate four-role synthetic chains in the same word codes. Encode each local shift with the pseudoinverse of its four codes. Supply only the paired roots. Build F by aligning successive operator powers from each root, then decode the other three roles among the four destination candidates. This assumes synchronized deterministic steps. Across four transfers the 32/128/512 codes each gave 12/12, versus direct cosine 3/2/3. Permuting non-root destinations gave 0 throughout and maximum Frobenius residuals ‖FA − BF‖ of 3.404/2.923/2.712. Both correct and zero maps had residual below 0.000001. The zero map recovered nothing. Check coverage alongside commutation. Chain depth uniquely identifies each role here, so branching remains an open test.

## Tokenization

Aggregate counts cannot recover sentence boundaries. Use a separate controlled 192-sentence factorial fixture, holding out every seventh sentence before ex27 full-frame induction. Exact three-part segmentation was 11/28 with whitespace and 28/28 with induced chunks, including chief pilot. This tests unseen combinations of familiar spans. It says nothing yet about spontaneous story phrase discovery.

The large loss on known paths motivates separating exact routing from approximate similarity.
