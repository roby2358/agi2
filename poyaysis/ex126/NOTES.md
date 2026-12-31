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
