# ex14 — Compiling an analogy into attention heads

**Four width-eight heads executed a full-rank 32-dimensional map with zero gradient updates.** We could also select between two equally valid analogies by changing a query. When the fitted analogy gave the wrong answer, the compiled heads gave exactly the same wrong answer.

Run `sh poyaysis/ex14/run.sh` from the repository root. [prompts.py](prompts.py) uses the repository PyTorch environment (override PYTHON). The script uses uv with NumPy 2.1.2 and SciPy 1.15.2 for [run.py](run.py). It regenerates [results](results/) and checks the forward passes, spectra, attention probabilities and individual translation predictions. It reads ex13's saved graphs, splits and final scores. No checkpoints or training runs are needed.

## 1. Decide which analogy to execute

Start with ex13's clean ring A0. Label the vertices with the two independent sets of opaque IDs. P sends each source to the target at the same position. H first moves 16 places around the source ring. A half-turn commutes with a step and also with reflection because +16 and −16 are equal modulo 32.

P and H disagree on **every** answer. Both gave zero commutation error for both verbs at every position and requested address under hard routing. This is why the query needs a map ID. Preserving the relations alone leaves a choice.

We also rotated the source and target coordinates independently, giving the dense map YᵀPX for row codebooks X and Y. We conjugated the relation matrices and decoded with Y. The fourth test map was .75P + .25H. See [reference matrices](results/references.npz).

## 2. Write the weights

[The compiler](compiler.py) splits the SVD into groups, placing the square root of each singular value on each side of the value and output product. The last group gets zero padding if needed. Each head reads the source block and writes into the initially empty target block. The final query retains its residual, but the readout sees only the target block. This is one frozen attention layer without biases, normalization, dropout or MLP. Only the final causal position is evaluated.

First bypass Q and K with a mask. Test each basis vector, 64 random combinations and zero for each map, precision and width (8 and 32). We also checked decoded IDs through the codebooks. The largest relative forward error was 4.24 × 10⁻¹⁵ or less in float64 and 1.81 × 10⁻⁷ or less in float32. Zero produced zero. The largest relative matrix errors were 1.76 × 10⁻¹⁵ and 1.04 × 10⁻⁷ respectively. [Numerical checks](results/checks.csv)

### What survives compression?

Sweep widths 4, 8, 12, 16 and 32 and every head budget through full rank. The measured Frobenius error matched the discarded singular-value norm within 10⁻¹⁰ throughout. [Budget sweep](results/budget.csv) includes numerical rank, entropy effective rank and top-score ties within 10⁻¹⁰.

| Width-eight heads for the mixture | Rank | Frobenius error | Mean commutation residual | Tied queries out of 32 |
|---|---:|---:|---:|---:|
| 1 | 8 | 3.464 | .477 | 32 |
| 2 | 16 | 2.000 | < 10⁻¹⁴ | 32 |
| 3 | 24 | 1.414 | .156 | 2 |
| 4 | 32 | < 10⁻¹⁴ | < 10⁻¹⁴ | 0 |

The two-head result is particularly revealing. The mixture has singular values 1 and .5, each repeated 16 times. Keeping the first half preserves the part unchanged by a half-turn. Each pair of opposite points now gets the same output, halfway between the answers. **The compressed map still intertwines perfectly but loses the distinction we needed.** Adding a third head improves reconstruction while worsening commutation. Tied argmax scores and cuts inside repeated singular values depend on numerical choices. P has a completely flat spectrum.

Residual here means the norm of FA − BF divided by the sum of the norms of FA and BF, averaged over the two verbs, using Frobenius norms.

## 3. Ask for a map and an address

The saved [weights](results/weights.npz) and [manifest](results/manifest.json) use 83 coordinates, with 32 each for source and target, seven keys including null, and 12 query features for two maps times six addresses. We reloaded them before testing. [One trace](results/trace.json) shows all eight writes for map H at address zero.

We permuted candidate positions and tested all 32 entities at all six addresses with one, two or six candidates. Q selects the requested key for active heads and the null key for inactive heads. The query itself has zero key and payload. For n eligible tokens the selected mass matched exp(m)/(exp(m) + n − 1) within 10⁻¹². With two maps, six candidates, null and query, n is eight.

| Margin | Selected mass | Inactive mass on candidates | Mean vector error | Top-1 |
|---|---:|---:|---:|---:|
| 2 | .513519 | .416984 | .535245 | 100% |
| 5 | .954959 | .038607 | .049556 | 100% |
| 10 | .999682 | .000272 | .000350 | 100% |
| 20 | .999999986 | 1.24 × 10⁻⁸ | 1.59 × 10⁻⁸ | 100% |

[Routing sweep](results/routing.csv) reports absolute worst step and reflection errors when only the selected payload changes, alongside the underlying OV residual. At margin two the latter was zero while the former reached .417. A correct label can hide a substantial error in a vector passed to the next layer.

With six candidates and two maps at margin 20, cycling the keys left OV intact and missed every answer. Replacing the output factors with random orthonormal columns also missed every answer. Removing one singular component per group retained 31 of 32. In a separate [single-map stress test](results/repeated.csv), five copies of one distractor pooled their votes. They beat the source on every query at margin one and lost every time at margin two. The crossover is exp(m) = 5.

## 4. Could ex13 see the computation?

Apply [ex13's geometry routines](../ex13/geometry.py) to the dense model's actual OV products and codebooks. In known coordinates the wide head's residual was below 10⁻¹⁴. The four narrow heads averaged .608 individually and below 10⁻¹⁴ together. Both constructions retrieved 32 of 32. [Probe results](results/probes.csv)

Keeping all 31 centered PCA directions retained perfect retrieval. The 31-dimensional operator diagnostic refits on all edges, while the separate held-out edge scores were only 25% on each side. With eight PCA directions the assembled residual rose to .747 and retrieval fell to 11 of 32 for both constructions. Equal singular values leave the two PCA fits free to retain incompatible directions. An eight-dimensional probe can miss even a single exact head. This control tests ex13's geometric analysis on isolated blocks, without the additional problem of locating them inside a trained stack.

## 5. Fit from anchors and replay ex13

For each of five seeds per condition, fit each direction independently using [ex08's solver](../ex08/intertwining.py). Use one-hot local IDs and the two observed transition matrices directly. This avoids collapsing the symmetric ring to identical walk-count features. Minimize squared error on the 20 training pairs plus the two squared commutation errors and 10⁻⁵ times squared map norm. No validation or test pairs enter the fit. Score eight test positions per direction. [Fitted matrices](results/fits.npz) and [comparison](results/comparison.csv)

| Changed target edges | Mean fitted residual | Direct fit | Compiled fit | Compiled oracle | ex13 GPT |
|---|---:|---:|---:|---:|---:|
| 0 of 64 | .00000152 | 80/80 | 80/80 | 80/80 | 0/80 |
| 3 of 64 | .09993 | 80/80 | 80/80 | 80/80 | 0/80 |
| 13 of 64 | .22586 | 76/80 | 76/80 | 80/80 | 0/80 |

Each clean translation appears 16 times with varying selector positions. Replaying ex13's seeded distractors preserved every compiled prediction too. GPT distractor accuracy was 0%, 0% and .39%. The four fitted misses were reverse translations in C0 and C1 and one in each direction in C4. Hard compilation error stayed below 8 × 10⁻¹⁵. Margin 20 changed fitted vectors by less than 5 × 10⁻⁹ in Euclidean norm.

The oracle receives every pairing, including the original answers where edges changed. The fitted method receives explicit matrices, matched verb labels and a specified objective. Its adapter uses the source domain to select a directional model, converts the selector to an address, ignores padding and out-of-domain distractors, and places target scores in a 72-entry vector with zeros elsewhere. Each directional model stores 10,064 scalars including fixed embeddings, readout and zeros. The two-map demonstration stores 26,809. Ex13's 179,928-parameter pre-normalized four-block GPT learned from four-token prompts across both directions and multiple tasks. Its final scores come from [ex13's summary](../ex13/results/summary.csv).

The comparison shows what becomes possible once we supply the relational structure and a way to fit F. It leaves open whether gradient training discovers that procedure. The clearest distinction here is between finding an analogy, preserving the distinctions it needs, and getting the right input to it. Each can fail independently.
