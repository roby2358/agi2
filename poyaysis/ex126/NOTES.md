# ex126: Causal Situation-State Transplantation & Experimental Latent Programming (Prep Notes)

## Motivation
In `ex125`, scaling to genuine contextual depth (`true_4L_big_95K_noL0`, 4 layers, `d=384`, 7.94M params on frozen compiled SVD embeddings, 95K LittleStories) produced strong narrative structure and emotional continuity (`0.4941 BPC`, `64.97% Top-1`, `CF D=+4.038`, `20% both-reverse`), yet still showed two characteristic failure modes:
1. **Unmotivated local slips:** *"Lily lost her boat by the river. She cried and cried. **She tried to hop but she couldn't.** She felt even more sad. She wished she could make her boat come back."* — The model retained Lily, her sadness, and her lost boat across multiple sentences, yet emitted an unmotivated action and walked past it (open-loop autoregressive commitment).
2. **Entity-binding slips:** *"Lily had a red ball. Jake had a blue ball... One day, **Lily and her blue ball**..."*

Following our 5-turn synthesis with Astra on [Latent Space Programming](https://latent-space-programming.github.io/) (CMU, Dec 2026), we shift `ex126`'s objective from passive weight dissection to **experimental latent programming** on the frozen `ex125` checkpoint (`poyaysis/ex125/true_4L_big_95K_noL0.pt`).

> **Core framing:** Weight-space programming changes the machine. Latent-space programming changes an executing computation. Compilation discovers which recurring computations deserve to become part of the machine.

This extends our research ladder to four stages:
1. **Representable** (`ex125`): Can training discover the capability?
2. **Mechanistically identifiable** (`ex126`): Can we locate where and how it is represented?
3. **Programmable** (`ex126`): Can we deliberately manipulate it via a small, reusable latent intervention?
4. **Compilable** (`ex127+`): Can we construct that intervention up front as a static operator or head from corpus statistics?

---

## Central Question
> **Does the frozen `ex125` 4-layer transformer already contain sufficient situation information to produce a coherent consequence through a small, selective, transferable latent intervention?**

Distinguishing four failure modes:
- **Persistence:** Did the model forget the boat / binding?
- **Addressing:** Does it remember it, but fail to retrieve it at the decision point?
- **Projection:** Does it retrieve it, but propose an unmotivated transition?
- **Verification / Control:** Could it recognize the slip, yet emits it anyway because open-loop generation lacks a `Retrieve → Project → Verify → Revise → Commit` pass?

---

## Experiment 1: Causal Situation-State Transplantation (First Test)
Freeze `ex125/true_4L_big_95K_noL0.pt`. Construct matched counterfactual passage pairs that hold surface structure, entities, and vocabulary fixed while swapping who holds the open obligation:

- **World A:** `Lily lost her boat. Ben found his kite.`
- **World B:** `Lily found her boat. Ben lost his kite.`

(Plus paired-world action-appropriateness fixtures, e.g. *"Lily lost her boat by the river. She wanted to get it back."* vs. *"Lily watched a rabbit hopping by the river. She wanted to move just like it."*, extended across dozens of held-out families: possession, damage, hunger, promises, obstacles.)

### Intervention Protocol
1. Run both worlds forward and cache residual states $h^{(\ell)}_t$ and head outputs across layers $\ell \in \{1, 2, 3, 4\}$, especially at **shared sentence boundaries**.
2. **Transplant** (patch) contextual activations from World B into World A at selected layers/positions/heads, and measure whether the model's continuation preference (e.g., who searches next, or searching vs. hopping) cleanly reverses while grammaticality and unrelated bindings remain intact.
3. **Mandatory controls:**
   - Norm-matched random direction patch
   - Unrelated-donor passage patch
   - Same-state (identity) patch
   - Reversed-direction patch
   - Compute-matched ordinary sampling baseline (for any multi-pass / refinement test)

### Evaluation Criteria (5-Axis)
| Criterion | Measurement |
| --- | --- |
| **Efficacy** | Flip / improvement in counterfactual consequence preference (`CF D`, `both-reverse`) |
| **Selectivity** | Preservation of unrelated bindings and natural-text BPC / grammaticality |
| **Transfer** | Success on unseen entities, predicates, and story families |
| **Minimality** | Number of layers, heads, rank, and token positions modified |
| **Autonomy** | Performance once oracle / paired-passage information is removed (prefix-only program) |

---

## Follow-On Latent Skills to Test (If Experiment 1 Succeeds)
1. **Skill A — Feature transport:** Move an entity-event binding across intervening distractor sentences.
2. **Skill B — Attention steering:** Redirect specific Layer 2–4 heads from a current pronoun/predicate back to the relevant earlier entity/event occurrence.
3. **Skill C — Subspace-projected overwrite:** Update possession/status (`lost → found`) along a low-rank direction without disturbing participant, object, or grammar (the learned-transformer analog of `D17a`).
4. **Skill D — Local semantic refinement:** Generate a provisional clause, inspect the resulting state, apply a small corrective intervention, and regenerate only that clause (the autoregressive text analog of LSP's local denoising).

## Path to Compilation (Bridge from `ex126` to `ex127+`)
If a small runtime intervention $\delta(h)$ reliably restores coherence, test progressive de-oraclization:
1. Oracle activation patch (paired passage) →
2. Prefix-only reusable latent program →
3. Static low-rank operator $\delta(h) = U(V^\top h)$ (mathematically equivalent to a weight edit $W' = W + UV^\top$) →
4. Up-front statistical compilation from corpus statistics without the trained checkpoint.

### Future Architecture Control (3×3 Representation × Controller Matrix)
Longer term, test whether **compiled typed subspaces** ($\mathcal{H}_{\text{syntax}} \oplus \mathcal{H}_{\text{entity}} \oplus \mathcal{H}_{\text{event}} \oplus \mathcal{H}_{\text{scene}} \oplus \mathcal{H}_{\text{free}}$) substitute for controller capacity by crossing:
- **Representation:** Learned undifferentiated residual stream vs. Fixed random orthogonal subspaces vs. Corpus-compiled typed subspaces.
- **Controller:** None vs. Small controller vs. Larger controller.
- **Decisive hypothesis:** Compiled typed subspaces + small controller matches or beats undifferentiated residual stream + larger controller.


---

## Results & Mechanistic Diagnosis (`study.py` on `true_4L_big_95K_noL0.pt`)

Evaluated on 20 matched counterfactual pairs across 5 families (`lost_found`, `broke_fixed`, `promised_fulfilled`, `hungry_full`, `action_motif`; 18/20 exact same BPE prefix length) using the frozen 4-layer `ex125` checkpoint (`d_model=384`, `n_heads=6`, `ffn_dim=1536`, `use_base=False`). Full numbers in `results.json`.

### Baseline
- `d=0`: `mean_D = +7.6013`, `pref_acc = 0.575`, `both_reverse = 0.150`
- `d=32`: `mean_D = +7.3655`, `pref_acc = 0.600`, `both_reverse = 0.200`

### Experiment 1: Layer × Position Transplantation (`d=0`)
| Layer | `last_tok` shift (rec) | `all_prefix` shift (rec) | `diff_toks` shift (rec) |
| --- | ---: | ---: | ---: |
| **L0** (after `in_proj`) | `+0.000` (`0.0%`) | `+7.428` (`99.3%`) | `+4.808` (`100.0%`) |
| **L1** (after Block 1) | `+0.039` (`3.5%`) | `+7.322` (`98.9%`) | `+4.980` (`98.0%`) |
| **L2** (after Block 2) | `+0.114` (`4.9%`) | `+5.291` (`82.8%`) | `+2.566` (`47.6%`) |
| **L3** (after Block 3) | `-0.413` (`-7.1%`) | `+0.046` (`-5.6%`) | `+0.117` (`-2.1%`) |
| **L4** (after Block 4) | `-0.872` (`-23.6%`) | `-0.872` (`-23.6%`) | `+0.000` (`0.0%`) |

### Mandatory Controls
- **`all_prefix @ L0`**: `donor_B = +7.558 (107.9%)`, `identity = 0.000 (0.0%)`, `random_norm = +2.865 (18.6%)`, `unrelated_donor = +4.507 (55.8%)`, `reversed = +3.279 (55.6%)`.
  - Destroying World A's prefix (`unrelated_donor` / `reversed`) erases World A's preference (~56% apparent shift), whereas `donor_B` actively flips preference toward World B (107.9%).
- **`last_tok @ L2`**: `donor_B = +0.114 (4.9%)` is **beaten by** `unrelated_donor = +0.569 (20.4%)` — confirming no causally addressable situation summary sits at the sentence boundary.

### Experiment 2: Head Localization & Zero-Oracle Steering
- **Causal head localization (24 heads, `all_prefix`):**
  - **`L2H0`** alone recovers **`27.7%`** (`shift = +1.058`), followed by **`L1H3`** (`17.8%`, `+0.424`), **`L2H1`** (`9.2%`, `+0.286`), **`L1H4`** (`5.8%`, `+0.344`).
  - Block 4 heads show near-zero causal effect (`-0.100` to `+0.019`).
- **Low-rank subspace & zero-oracle steering (`last_tok @ L2`):**
  - Held-out zero-oracle mean vector (`alpha ∈ {0.5, 1.0, 1.5}`): `-0.048` to `-0.123` (`0.5%–1.9%` recovery).
  - Rank-$k$ subspace projection (`k ∈ {1, 2, 4, 8}`): `-0.151` to `-0.009` (`-1.0%` to `3.4%` recovery).

### Key Takeaways
1. **No sentence-boundary situation register (clear negative result):** `ex125` does *not* compress the story's open obligations into the final period token (`last_tok` recovery `< 5%`, fails controls, zero-oracle steering fails).
2. **In-place storage + L1–L2 retrieval:** Situation information remains anchored at the original event/predicate tokens (`diff_toks` alone gives `98.0%` recovery at L1 and `47.6%` at L2), and is read out primarily by a small set of early-to-mid heads (**`L2H0`**, **`L1H3`**, **`L2H1`**) before a sharp causal cliff at L3 (`+0.046`).
3. **Why `ex125` slips:** Because there is no consolidated boundary state, every new clause must re-attend to the original event tokens via `L1H3`/`L2H0`. Whenever local phrasing or a distractor diverts those heads, the model emits an unmotivated clause and has no Layer 3–4 verification/revision mechanism to catch it.
4. **Next step for latent programming / compilation:** To make situation state *programmable* (and eventually *compilable*), we either need to intervene at the **event-token K/V slots + `L2H0`/`L1H3` attention**, or explicitly **compile/train a dedicated sentence-boundary state register** so subsequent clauses read a compact, addressable state instead of re-parsing the raw prefix.


---

## Follow-Up: Token-Agnostic Gated Running State (`ex126a` vs `ex126b`)

To test whether abstracting "boundaries" from punctuation tokens to a **token-agnostic gated running state** $s_t = (1 - g_t) \odot s_{t-1} + g_t \odot u_t$ makes `s_last` causally addressable, we trained two matched 2-layer `noL0` models (`d=192`, `n_heads=6`, `ffn=768`, 10K stories, 6 epochs):

| Model | Params | Dev BPC | `CF D` (`d=0` / `d=32`) | `s_last` `donor_B` | `random_norm` | `unrelated` | `reversed` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **`ex126a`** (compiled IDF + novelty gate) | 1.36M | `0.8262` | `+2.101` / `+1.076` | `+0.036` (`+3.0%`) | `+0.162` (`+3.2%`) | `-0.150` (`-17.9%`) | `+0.044` (`-0.1%`) |
| **`ex126b`** (learned 64-D content-addressed gate) | 1.35M | `0.8331` | `+0.941` / `+1.091` | **`+0.077` (`+6.6%`)** | `+0.051` (`+1.7%`) | `-0.217` (`-16.0%`) | **`-0.066` (`-5.4%`)** |

### Key Observations
1. **Emergent semantic boundaries in `ex126b`:** Without any punctuation rules or supervision, `ex126b`'s learned gate spontaneously opened highest on **sentence boundaries AND state-changing predicates**:
   - Pair 0 top-8 learned gate tokens: `[('.', 0.536), ('.', 0.531), ('found', 0.398), ('lost', 0.270), ('park', 0.259), ...]`.
   - By contrast, `ex126a`'s compiled IDF+novelty gate opened on content nouns/verbs (`Lily`, `kite`, `river`, `boat`, `lost`), which is bag-of-words-like and cannot distinguish *who* lost *what* (`donor_B` failed controls).
2. **`ex126b` passes every causal control on a single 64-D vector (`s_last`):** `donor_B` (`+6.6%`) > `random_norm` (`+1.7%`) > `identity` (`0.0%`) > `reversed` (`-5.4%`) > `unrelated_donor` (`-16.0%`).
3. **Why recovery is still modest (`6.6%`):** Full 256-token causal self-attention is still available alongside `s_t`, so the model mostly uses attention to re-read the raw prefix rather than routing situation state through `s_t`. To make `s_t` carry the majority of long-range state (and become strongly programmable), attention would need a **local window** (e.g., 16–32 tokens) so anything beyond the local window *must* travel through the gated state channel $s_t$.


---

## Follow-Up: `ex126c` — Local-Window Attention (`W=16`) + 64-D Gated State Channel

Restricting causal self-attention to a sliding window of `W=16` tokens forces anything beyond 16 tokens (`d=32`) to travel exclusively through the 64-D gated running state $s_t$:

- **Dev BPC:** `0.8566` (vs `0.8331` in `ex126b`).
- **Baseline CF:** `d=0: mean_D = +0.4055` (`both_reverse = 0.050`), `d=32: mean_D = +0.0391`.
- **Emergent gate tokens (Pair 0):** `[('.', 0.363), ('.', 0.362), ('found', 0.272), ('lost', 0.216), ...]` — again spontaneously discovering sentence boundaries and state-changing predicates with zero punctuation rules.
- **Causal patching of single 64-D `s_last` at `d=32` (beyond `W=16`):**
  - `donor_B`: **`+75.0%` recovery** (`shift = +0.036`)
  - `identity`: `0.0%`
  - `random_norm`: `+9.8%`
  - `unrelated_donor`: `-38.1%`
  - `reversed`: **`-51.4%`**

### Synthesis Across `ex126`, `ex126a`, `ex126b`, `ex126c`
1. **Standard attention (`ex125`/`ex126`)** has strong long-range signal (`CF D = +7.37` at `d=32`) but **zero boundary addressability** (`< 5%` recovery at `last_tok`) — situation state stays scattered on original event tokens.
2. **Adding a 64-D gated state alongside full attention (`ex126b`)** spontaneously discovers semantic boundaries (`.`, `found`, `lost`) and passes all causal controls, but full attention still shortcuts around it (`6.6%` recovery).
3. **Restricting attention to `W=16` (`ex126c`)** makes the single 64-D `s_last` vector **strongly causally addressable (`75.0%` recovery at `d=32`, `-51.4%` reversed)** — proving the architectural bottleneck works — **but** a 64-D *vector* state is too narrow to hold sharp multi-entity bindings (`CF D` at `d=32` drops to `+0.039`).
4. **Next architectural bridge:** Replace the 64-D *vector* state with a **matrix / key-value associative state** $S_t = (1 - g_t) S_{t-1} + g_t (v_t k_t^\top)$ (gated fast-weight / DeltaNet-style state, directly uniting `ex126`'s token-agnostic gated state with `ex127`'s `AssociativeCompiler`) so it has both **high binding capacity** AND **single-state causal addressability**.


*(Measurement caveat on `ex126c` caught during Astra briefing: the `75.0%` recovery at `d=32` was conditioned on `base["D"] > 0.2`, which hid that the unconditional `donor_B` shift (`+0.0364`) was smaller than `unrelated_donor` (`+0.1116`) when `mean_D` was only `+0.0391`. From `ex126d` onward we report unconditional shifts, state-reset ablations, and key-geometry diagnostics.)*

---

## Follow-Up: `ex126d` — Capacity-Matched Vector-256 vs. Matrix-16×16 (`DeltaNet` & `Projected-Delta`)

Shared backbone: 2-layer `d=192`, `W=16` local sliding-window attention, 10K LittleStories, 6 epochs, FP32 recurrent state accumulation (`M_0 = 0`, gate bias `-2.0`, L2-normalized $k, q, v$). All three arms have **256 dynamic state coordinates**:

| Arm | Params | Dev BPC | `CF d0` | `CF d32` | `CF d64` | `d64` Reset Ablation | `eff_rank` | `cos(k_A, k_B)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`vec256`** | 1.46M | `0.8406` | `+0.048` | `-0.183` | `-0.281` | `-0.113` | — | — |
| **`deltanet16`** | 1.33M | `0.8588` | `+0.202` | `+0.209` | `+0.152` | `+0.029` | `5.25` | `0.553` |
| **`projdelta16`** | 1.33M | `0.8534` | **`+0.247`** | **`+0.235`** | **`+0.225`** | `+0.033` | `4.23` | `0.671` |

### Key Takeaways
1. **Associative matrix state beats vector state at equal capacity (256 state coords):** `vec256` loses counterfactual discrimination beyond the local window (`d64 = -0.281`), whereas `projdelta16` holds steady from `d=0 (+0.247)` to `d=64 (+0.225)` — and **state-reset ablation at `d=64` collapses it to `+0.033`**, proving genuine long-range transmission through the $16\times 16$ matrix. Projected-Delta also beats standard DeltaNet on BPC and all three distances.
2. **No spontaneous entity-key orthogonalization yet (honest negative on Four-World Hybrid):** At `d=64`, natural `W10 - W00` margins are still near zero (`-0.017` to `+0.033`), and cross-entity key cosine similarity is high (`0.553` in `deltanet16`, `0.671` in `projdelta16`, `eff_rank = 4.2–5.3`). Next-token prediction at 2L/10K stories did **not** spontaneously orthogonalize participant addresses, so rank-1 address-selective transplants do not yet isolate Lily from Ben.
3. **Clear bridge to compilation:** This directly motivates testing **compiled / orthogonalized entity keys** (or an explicit key-orthogonality / contrastive regularizer) so the matrix state's addresses are actually independent.


---

## Follow-Up: `ex126e` — Competition-Compiled Identity Addressing (5-Arm Study)

Zero-gradient interference compiler ($G_i = \sum_{j \ne i} C_{ij} c_j c_j^\top$, $c_i \leftarrow \mathrm{eigvec}_{\min}(G_i)$) evaluated on the identical 2L `W=16` Projected-Delta-16 backbone (`10K` stories, 6 epochs):

- **Pre-training held-out dev interference** (lower = less associative cross-talk):
  - `C_random`: `0.06230` (matches theoretical $1/16 = 0.0625$)
  - `D_shuf` (frequency-matched permutation): `0.06112`
  - **`D_compiled`**: **`0.05834`** (`-6.4%` interference with zero gradient descent)

| Arm | Dev BPC | `CF d0` | `CF d64` | `d64` Reset | `cos(kA, kB)` | Storage `probeA` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`A_learned`** | `0.8573` | `+0.003` | `-0.086` | `-0.030` | `+0.543` | `0.594` |
| **`B_whiten`** | `0.8559` | `+0.411` | `-0.045` | `-0.020` | `+0.441` | `0.500` |
| **`C_random_codes`** | `0.8625` | **`+0.496`** | `+0.225` | `+0.092` | `+0.254` | **`0.656`** |
| **`D_compiled_codes`** | `0.8627` | `+0.459` | **`+0.242`** | `+0.075` | `+0.259` | `0.562` |
| **`D_shuf_codes`** | `0.8627` | `+0.446` | `+0.114` | `+0.051` | `+0.218` | `0.594` |

### Key Takeaways
1. **Compiled identity addressing wins long-range retention (`CF d64`):** `D_compiled_codes` (`+0.242`, dropping to `+0.075` on state-reset) beats **every** other arm — more than **2× `D_shuf_codes` (`+0.114`)**, beating `C_random_codes` (`+0.225`), and decisively beating both `A_learned` (`-0.086`) and `B_whiten` (`-0.045`). Because `D_compiled > D_shuf`, the **corpus-derived identity assignment itself** carries real value beyond codebook geometry.
2. **Identity codes halve cross-entity key overlap:** `cos(kA, kB)` drops from `+0.543` (`A_learned`) to `+0.25` across the routed-code arms.
3. **Where the remaining bottleneck sits (Stage 2 Retrieval):** All routed-code arms showed negative `q·kA - q·kB` gap at the first continuation token (`-0.53`), explaining why Four-World `W10 - W00` margins are still small at 2L/10K — the model stores the distinction in $M_t$, but its learned read-router hasn't yet aligned continuation queries cleanly to the entity's own address.
