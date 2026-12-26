# ex80d · Can we port the discrete procedure?

## Hypothesis before running

We can rearrange Daughter's discrete simulator into a character-at-a-time
program with an explicit history and a ledger of candidate scores. Matrix
operations are allowed. The program should reproduce the entire discrete
probability distribution within 1e-10 total variation per prefix, including
the switch back to learned copying after a triple. Check agreement with
the original Daughter separately. A faithful port would establish that
we understand the data dependencies well enough to change the execution
architecture. It would leave open what the learned coordinates represent.

## Result

The Python procedure reproduced every discrete C winner on 14,336
positions. The largest total variation across the 384-way distributions
was 1.87 × 10⁻¹⁵ rounded up. We kept the learned arithmetic and changed
how we organize and execute it. This is a numerical port of one discrete
strategy. It does not establish that we can infer the same strategy
without the checkpoint, or that its learned features have human names.

| Reference | Positions | Top choices shared | Mean TV |
|---|---:|---:|---:|
| Discrete C, ordinary | 12,288 | 12,288 | 3.57 × 10⁻¹⁶ |
| Discrete C, random with forced runs | 2,048 | 2,048 | 3.74 × 10⁻¹⁶ |
| Discrete C, triple fallback subset of both | 286 | 286 | 3.44 × 10⁻¹⁶ |
| Original Daughter, ordinary | 12,288 | 10,608 (86.33%) | .09090 |

The ordinary panel uses the public simulator's seeds 8140 and 8141,
96 sequences of 64 characters each per seed. We compare at every position
including the start marker, feeding identical prefixes. The stress panel
uses 32 sequences of length 64 and seed 804. Only 61 ordinary positions
triggered the fallback. A preliminary check on ex80's separate test.npz
(seeds 8020–8021) also matched discrete at all 12,288 positions, with
10,682 Daughter matches. These are fidelity checks on generated inputs.
They say nothing about whether a continuation is good poetry.

## What moved into procedures

The public C simulator already uses incremental inference. Here the
history belongs to a Poem instance. Each append consumes one character
and returns four arrays of candidate scores. We keep at most 128 positions.
Each poem has its own history, so callers can interleave them.

1. Record the current clause and slot. Vote on a group from the last eight
   characters with weights 8 down to 1, skipping separators and unknowns.
2. Retrieve evidence for a proposal. Use literal scores for the newest
   quarter of split key slots and literal values for the newest quarter of
   positions. For older symbols use group/equality scores and group values
   with a rank-eight correction expanded once when loading the snapshot.
   Apply the first pair of signed-route matrices with ReLU. Read the
   resulting state through the vocabulary projection and position bias.
3. Keep a 65-number record per position, comprising 64 projected coordinates
   and the normalized affine term. Score each record and its predecessor.
   Average the records **before** applying the linear write, using
   W(sum pᵢ zᵢ) = sum pᵢ Wzᵢ. This removes the two per-position write
   caches. Lift the adjustment and apply the second feed-forward operation.
4. Express the contextual correction as a difference in candidate scores.
   For readout R and normalized states u and v, Ru + R(v − u) = Rv.
   Add the calibrated topic offset as a separate contribution.
5. Score potential copies with 25 fields covering local identity, group,
   matched suffix, recency, clause role, alignment and topic evidence.
   After three identical tokens, use learned copy scores on the saved final
   states. Resume rules as soon as the run ends.
6. Merge copy opportunities by character with log-add-exp. Combine those
   totals with the vocabulary scores and normalize once over 384 candidates.
   This gives the same distribution as normalizing all positions alongside
   the vocabulary and scattering the copy probabilities afterward.

The interpreter still does normalized weighted retrieval, which is
mathematically attention. It uses real-valued states, matrix products,
calibrated tables, and nonlinear activations. The procedure separates
observable contributions without claiming the checkpoint explicitly
proposes a character internally. The early candidate list is a diagnostic.
The contextual operation reads the proposal state, not a chosen word.

## A reversal worth inspecting

Run `./repl.py` and enter `我愛你，你愛` (“I love you, you love …”).

| Candidate | Proposal | With context | With topic | With copy |
|---|---:|---:|---:|---:|
| 你 (you) | 39.79% | 33.47% | 33.92% | 42.51% |
| 我 (me) | 25.33% | 43.66% | 43.67% | 37.69% |

The proposal favors 你. Context promotes 我. Copy restores 你. Exact
Daughter ends at 59.00% for 我 in the parent ex80 trace. That trace
includes the pointer in every column. The first three columns here show
vocabulary contributions alone, each normalized for inspection.

### Is that reversal typical?

Across the ordinary panel the proposal alone agreed with Daughter 8,156
times. Compare successive columns in the order above, counting changes
from a different winner to Daughter's winner as gains and the reverse as
losses. A flip can also exchange two different wrong answers.

| Contribution | Flips | Gained | Lost | Total matching Daughter |
|---|---:|---:|---:|---:|
| Context | 2,391 | 1,608 | 325 | 9,439 |
| Topic | 303 | 123 | 109 | 9,453 |
| Copy | 2,457 | 1,698 | 543 | 10,608 |

Copy helps overall. The 543 losses give us specific cases to investigate.
The contribution counts depend on ordering. The small topic increment
measures only the final calibrated bias, not all semantic computation.

## Reproduce

From ex80d, run `just cc-build` to export the numerical snapshot from
the sibling daughter-eim1-simd repository (tested at 6c2ffe6, AVX2).
Override DAUGHTER_SIM with an absolute path if necessary. This requires
the simulator's build inputs and calibration. The roughly 20 MiB native
double snapshot is ignored by git. Rebuild after simulator changes.

Run `cat example.txt | ./repl.py` or `just repl`. Inference uses only
Python, NumPy, ex76/config.json and the snapshot. The REPL shows the
winner at each stage plus the final top five. `/poem 今夜的月` samples
up to 64 more characters with seed 804 and temperature .85.

Run `just test` for full-window comparisons and history checks.
`just cc-run` regenerates results.json. Evaluation additionally requires
ex80's PyTorch and safetensors setup and the ex76 checkpoint. Only the
export and evaluation steps call C. No new parameters were fitted.
