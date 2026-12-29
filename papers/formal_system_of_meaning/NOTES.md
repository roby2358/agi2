# Formal System of Meaning — Design Notes

Notes on what is required to turn [Proposal for a Calculus of Meaning](../proposal-for-a-calculus-of-meaning/proposal-for-a-calculus-of-meaning.md) and [ONTOLOGY_MATH.md](../../poyaysis/ONTOLOGY_MATH.md) from a typed mathematical specification into a machine-checked **formal system** (e.g. in Lean 4). Parked until **forward projection** is clearer.

---

## Five Requirements

### 1. Fixed Formal Syntax (Signature & Term Rules)
Declare the exact sorts and term-forming operations:
- **Sorts:** `Token`, `Passage`, `State`, `Probe`, `Value`
- **Operations:** concatenation $Xw$, probe evaluation $M(X)$, abstraction $F(X)$, state update $V_w(s)$, first difference $D_w M(X)$, ordered interaction $I_{u,v}(X)$.
- **Partiality:** Explicitly formalize the admissible domain $\mathcal{D} \subseteq \Sigma^*$ of well-formed passages so swaps like $Xvu$ and interactions $I_{u,v}(X)$ are only formed where both orderings are grammatical/valid.

### 2. Unified Value Algebra
Resolve the tension between real vector spaces (where $M(Xw) - M(X)$ is ordinary subtraction) and Belnap-style uncertainty (`True`, `False`, `Unknown`, `Contradictory`).
- **Cleanest path:** Represent probe outputs in a real vector space of belief/probability vectors with an explicit "unresolved" coordinate (or simplex point), so subtraction and linear maps are always well-defined without collapsing `unknown` into `false`.

### 3. Axioms & Derivation Rules (The Calculus)
Go beyond congruence characterizations (Propositions 1–2 / `L1`–`L8`) to equational and inference rules that derive new consequences without re-evaluating full passages:
- **Difference composition:**
  - $D_{uv} M(X) = D_u M(X) + D_v M(Xu)$
  - $D_{uv} M(X) = D_u M(X) + D_v M(X) + I_{u,v}(X)$
- **Order & revocation laws:** Conditions for $I_{u,v} = I_{v,u}$ (commuting grants) vs. $M(Xuv) \neq M(Xvu)$ (grant/revoke, overwrite).
- **Intertwiner algebra:**
  - Exact intertwiner closure (products, quotients, pipelines).
  - **$\epsilon$-intertwiner rollout-drift bounds:** How a one-step approximation error $\epsilon$ compounds over $k$-step rollouts (formalizing Section 6.1 and `ex116`).
- **Contextual addressing (`D25`):** Formalizing why single-token type reads collapse competing cues ($XAB \dots YAD$) while contextual keys or occurrence-preserving reads separate them.
- **Forward-projection / controllability rules:** *(Pending)* Conditions under which a state $s$ can be steered to a target probe value $q^*$ in $k$ steps.

### 4. Model Semantics & Soundness
Define the intended model classes:
1. Finite-state relational worlds (e.g., the Archive).
2. Linear state-space models and exact EMA intertwiner banks.
3. Contextual-addressing read/write processors (`D25`).

Prove **soundness** (every derived theorem holds in every model in the class), and aim for **completeness** on the linear / finite-state fragment via Myhill–Nerode and linear algebra.

### 5. Mechanization (Lean 4)
Formalize a compact **core calculus** (~300–500 lines of Lean 4):
- `Passage` monoid (with admissibility predicate)
- Vector-valued `Probe`
- `D_w`, `I_{u,v}`, exact and $\epsilon$-intertwiners + rollout-drift bound
- `D25` contextual-addressing lemma
- Forward-projection / controllability laws once settled.
