# ex14 — Compile intertwiners into attention heads

**Status** — Completed. See [methods and results](NOTES.md).

Given one or more maps F satisfying an intertwining equation, can we produce frozen transformer weights that execute the requested map on the requested entity with zero gradient updates?

Follow the direct weight construction in [ex07](../ex07/README.md). Use [ex13's ring](../ex13/EXPERIMENT.md) for a controlled comparison. Separate three sources of error throughout the experiment — finding the map, representing it at finite head width, and routing attention.

## 1. Define the compiler interface

Accept relation matrices, a map from source coordinates to target coordinates, head width, and a source-address convention. Return embeddings, Q/K/V/O weights, a fixed target readout and a manifest listing the coordinates and rank assigned to each head.

Start with three inputs to the compiler.

- The exact 32-by-32 permutation P from the ring generator.
- The same map expressed in independent orthogonal source and target bases. Transform the relation matrices and readout consistently. This tests dense maps.
- An estimated map fitted using only training anchors and within-world relations by the [ex08 method](../ex08/NOTES.md). Report its retrieval and residual before compilation, including noisy cases. Keep oracle and fitted results separate.

For a second selectable map use P composed with the half-turn of the source ring. A shift by 16 commutes with both step and reflection on this ring. Verify both maps on all positions. They preserve the same relations yet give different answers.

## 2. Compile the value and output projections

Allocate disjoint residual coordinates for addresses, source payload and initially empty target output. Let R extract the source block and B inject into the target block. Use column vectors, zero biases, no normalization, no dropout and a disabled MLP for the first implementation. Read only the target block after residual addition.

Take a compact SVD of the requested map and partition the singular components into groups G of at most the value width d_v. For each group write

$$W_V^{(G)}=\Sigma_G^{1/2} V_G^\top R,\qquad
W_O^{(G)}=B U_G\Sigma_G^{1/2}.$$

Pad unused value channels with zeros. Concatenate the output blocks in the same order as the heads. Then

$$\sum_G W_O^{(G)}W_V^{(G)}=BFR.$$

A rank-r map needs at least ⌈r/d_v⌉ heads in this linear construction. For example, four width-eight heads suffice for the full ring permutation. All component heads must attend to the same source. Individual SVD components need not intertwine. Measure both individual heads and their assembled map. This distinction is a control for ex13.

For a smaller budget retain the largest singular values and compare measured Frobenius error against the square root of the discarded squared singular values. Include a map with unequal singular values, such as the average of the two ring maps weighted .75 and .25. The full permutation has a flat spectrum and offers no preferred truncation.

## 3. Compile the query and key projections

First use a hard mask selecting the tagged source. This isolates arithmetic from routing. Then remove the source mask and keep only causal masking.

Give candidate tokens orthogonal address codes independent of their payloads. The final query carries the requested address and map ID. Use linear projections that send matching addresses to the same unit vector. Scale Q so that after division by √d_k the requested logit is m and all competing logits are zero. Include the query itself among eligible positions with zero key and zero payload. For n eligible positions and one match the expected source mass is

$$\alpha=\frac{e^m}{e^m+n-1}.$$

Compare predicted and measured mass at margins 2, 5, 10 and 20. Test one, two and six candidate tokens with permuted positions. Finite softmax mixes payloads. Report vector error even when the decoded answer remains correct.

For multiple maps, reserve a separate group of heads for each map. Encode the pair (map ID, address) as a one-hot query feature. A group's Q projection selects its requested address when active and a dedicated null address otherwise. Include one null token with zero payload. Allocate at least one key channel per address plus one for null. Verify inactive-group leakage. A zero query alone would give uniform attention.

## 4. Run the checks

1. In float64, verify the matrix identity and hard-routed forward pass on every basis vector and random linear combinations. Require relative error below 1e-10 for nonzero reference outputs and absolute error below 1e-10 for zeros. Repeat in float32 and report error separately.
2. Enumerate all 32 sources, both maps, both verbs and every address. Compare mapping after following a relation with following its counterpart after mapping. Measure disagreement with the supplied F separately from violation of the intertwining equation.
3. Sweep head width, number of available heads, routing margin and distractor count. Include a random OV replacement, permuted keys and removal of one rank component. Record parameter count, effective rank, routing mass, vector error, commutation residual and top-1 accuracy.
4. Feed the frozen model to ex13's instrumentation. Test recovery with known coordinate blocks first, then with estimated probes. Compare a single full-width head with the equivalent narrow group. If the probe misses a known computation, document that failure before interpreting negative results on trained models.
5. Compare with the trained model on identical held-out translation queries. Report any differences in inputs, normalization, parameter count and information supplied. The oracle compiler receives the complete map. Only the fitted-map condition tests generalization from anchors.

## 5. Interpret the outcome

The main success criterion is agreement with direct application of the supplied map at full rank under exact routing. Separately determine when learned-map errors, compression or soft attention change the decoded answer. A faithfully compiled bad analogy should retain its original defects.

Save the compiler manifest, frozen weights, reference matrices, numerical checks, width and routing sweeps, and one trace showing the contribution of every head to a single output. Record observations in NOTES.md after running.
