# Compiling an HPSG Grammar into Transformer Weights for Fact Acquisition and Transitive Question Answering

## Abstract

Prior work showed that an analytically compiled transformer can read fixed-template sentences (*“X reports directly to Y.”*) and fold their facts into a persistent feed-forward weight matrix across isolated processes. That construction relied on rigid token offsets: inserting a single adjective, switching to passive voice, or negating a sentence broke positional routing. We remove fixed templates by compiling a declarative **LinGO-style Type Description Language (TDL)** grammar—grounded in **Head-Driven Phrase Structure Grammar (HPSG)**—directly into PyTorch transformer weights with zero gradient steps.

Given a 141-type grammar ([reporting.tdl](../poyaysis/ex03/reporting.tdl)) and a frozen 4,096-token *Moby-Dick* BPE vocabulary, our compiler builds a deterministic `HPSGTransformer` with **no LayerNorms, no positional embeddings, and no explicit clause masks**. Its 39-dimensional embeddings encode a downward-closed syntactic type lattice alongside entity, predicate, voice, transitivity, polarity, force, and clause-boundary channels. Out of 166,845 total parameters, only **2,235 base weights are nonzero** (121 lexicon weights and 2,114 stick-breaking attention weights). Eight attention heads implement **Tan et al. (2025) stick-breaking attention** [6] in type-lattice space with a compiled `CLAUSE_END` barrier: matching dependents consume the remaining stick—giving nearest-constituent recency bias—while clause-ending punctuation breaks the stick to zero with zero value, isolating clauses implicitly without manual segmentation masks. Piecewise-linear ReLU gates then resolve passive voice, wh-filler-gap extraction, role inversion, negation, and lexicalized transitivity. Positive declarative facts fold via outer products into a single $30 \times 30$ feed-forward weight matrix (`memory.weight`), storing two non-interfering semantic relations (`report_rel` and `know_rel`) over 15 crew entities. In an isolated two-process experiment, a fresh model loaded with only `memory.weight` answers **22/22** English probes across original, blank, and edited passages (**66/66** total, with 12/22 answers updating after a passive-voice edit), compiles 10 diverse fact paraphrases into bitwise-identical weight matrices, suppresses negated distractors to zero, enforces clause-barrier and nearest-constituent recency bias, and separates multi-hop transitive reachability from `directly`-restricted and non-transitive queries.

## 1. Motivation: From Positional Templates to Compiled Syntax

In companion experiments, we showed that a linear-attention memory acts as a directed adjacency matrix whose repeated multiplication performs multi-hop lookup ([two-hop-linear-attention.md](two-hop-linear-attention.md)), and that a compiled transformer can fold two reporting sentences into a feed-forward weight update $\Delta W$ that transfers facts across isolated processes ([compiling-facts-into-transformer-weights.md](compiling-facts-into-transformer-weights.md)). Both results left a conspicuous boundary: **fixed surface syntax**. Every statement had to fit a 6-token template (*“X reports directly to Y.”*) so positional embeddings could hard-code which offset held the employee and which held the manager.

Natural English violates positional assumptions immediately. Consider ten ways of stating the same reporting fact, alongside negation, a second relation, and varied questions:

> *“The brave first mate Starbuck always reports directly to Captain Ahab.”*
> *“Queequeg was commanded by Starbuck.”*
> *“Stubb is above the bold sailor Tashtego.”*
> *“Starbuck does not report to Stubb.”*
> *“Who was Starbuck commanded by?”* · *“Is Ahab over Queequeg?”* · *“Does Ishmael know Ahab?”*

Here, the relevant entities appear at arbitrary token positions separated by determiners, adjectives, titles, auxiliaries, adverbs, and prepositions. Surface order no longer determines semantic role: *Ahab commanded Starbuck* and *Starbuck was commanded by Ahab* express the same directed relation in opposite linear orders, while *Ahab is above Starbuck* and *Starbuck is under Ahab* express it through converse prepositions. Worse, *Starbuck does not report to Stubb* names both entities in the exact surface pattern of a fact, yet must write **nothing** into memory.

One could bolt an external symbolic parser onto a neural memory, but our goal is stronger: **compile the parser itself into transformer weights** so that inference runs end-to-end on raw BPE token IDs inside a single `nn.Module`. Head-Driven Phrase Structure Grammar (HPSG) [1]—specifically the LinGO Type Description Language (TDL) tradition used by the English Resource Grammar [2, 3]—is uniquely suited to this compilation. In HPSG, grammatical knowledge lives in a **multiple-inheritance type hierarchy** and **typed lexical signs** whose syntactic and semantic constraints combine by unification. When the type hierarchy is finite, unification compiles directly into linear algebra.

## 2. Declarative Grammar and Type-Lattice Compilation

### The TDL grammar (`reporting.tdl`)

The entire linguistic specification lives in a single human-readable TDL file ([reporting.tdl](../poyaysis/ex03/reporting.tdl)) containing **141 types** and **70 single-token BPE lexicon entries** over the frozen 4,096-token *Moby-Dick* tokenizer ([tokenizer.json](../poyaysis/tokenizer.json)):

- **Syntactic categories (`cat`, 17 leaf types):** nominals (`entity_noun`, `wh_noun`), transparent noun modifiers (`det`, `adj`, `title`), predicate heads (`v_fin`, `v_base`, `v_part`, `prep_rel`), case/voice prepositions (`prep_to`, `prep_by`), auxiliaries (`aux_do`, `aux_be`), adverbs (`adv_pos`, `adv_direct`, `adv_neg`), and clause-ending punctuation (`punct_prop`, `punct_ques`).
- **Semantic predicates (`pred`, 2 active relations):** `report_rel` (marked `TRANS trans`) and `know_rel` (marked `TRANS intrans`), plus `none_rel` for non-predicative words.
- **Role order, force, and polarity:** `ROLE` $\in \{\text{direct}, \text{inverse}\}$, `SF` $\in \{\text{underspec}, \text{prop}, \text{ques}\}$, `POL` $\in \{\text{pos}, \text{neg}\}$, and `TRANS` $\in \{\text{trans}, \text{intrans}\}$.
- **Lexicon (70 stems):** 15 *Moby-Dick* crew names (`Ahab` through `Jonah`), 3 wh-pronouns (`Who`, `who`, `whom`), 22 transparent NP modifiers (`The`, `brave`, `first`, `mate`, `Captain`, `sailor`, etc.), 8 adverbs (`directly`, `always`, `still`, `not`, `never`, etc.), 2 voice/case markers (`to`, `by`), 6 auxiliaries (`does`, `did`, `Does`, `is`, `was`, `Is`), 10 reporting predicates (`reports`, `report`, `followed`, `follow`, `commanded`, `command`, `under`, `below`, `above`, `over`), 2 knowledge predicates (`knows`, `know`), and 2 punctuation marks (`.`, `?`).

Every lexical stem is validated at compile time to map to a single BPE token ID in `tokenizer.json`. (Notably, capitalized `Did` and `Was` split into two subword tokens in the *Moby-Dick* BPE vocabulary and are therefore excluded by the compiler, whereas `Does`, `Is`, `did`, and `was` are single tokens.)

### Downward-closed bitvector encoding of the type hierarchy

Let $L = \{\ell_1, \dots, \ell_{17}\}$ be the leaf types under `cat`. After resolving TDL inheritance, the compiler maps every syntactic type $\tau$ (leaf or supertype) to a binary indicator vector $b(\tau) \in \{0, 1\}^{17}$ whose $i$-th entry is $b(\tau)_i = 1$ if $\ell_i \le \tau$ in the TDL hierarchy, and $0$ otherwise.

For example, `v_part` has a single $1$ on its own leaf coordinate; `verb` has $1$s on `{v_fin, v_base, v_part}`; and `pred_head` has $1$s on `{v_fin, v_base, v_part, prep_rel}`.

**Why this matters:** Every word in a sentence has a leaf category $\ell$, so its category slice is one-hot. Testing whether token $x$ satisfies any supertype constraint $\tau$ reduces to a single inner product:

$$
b(\tau)^\top b(\ell) = 1 \quad \text{iff} \quad \ell \le \tau, \qquad \text{and } 0 \text{ otherwise.}
$$

More generally, unifying any two types $\tau_1, \tau_2$ in the lattice is elementwise minimum (logical AND) of their bitvectors, with $\sum_i \min(b(\tau_1)_i, b(\tau_2)_i) = 0$ signaling unification failure. Type checking requires no symbolic tree walk at runtime—it is a dot product.

### Compiled 39-dimensional token embeddings

Each of the 4,096 BPE tokens receives a 39-dimensional embedding partitioned into eight disjoint, interpretable channels:

| Channel | Dims | Width | Meaning compiled from `reporting.tdl` |
|---|---:|---:|---|
| `CAT` | 0–16 | 17 | One-hot leaf type in the `cat` hierarchy |
| `ENTITY` | 17–31 | 15 | One-hot identity for the 15 crew names |
| `PRED` | 32–33 | 2 | Semantic relation (`report_rel`, `know_rel`) |
| `ROLE_INV` | 34 | 1 | $1$ if lexical `ROLE = inverse` (`commanded`, `above`, `over`) |
| `TRANS` | 35 | 1 | $1$ if lexical `TRANS = trans` (`report_rel`) |
| `POL_NEG` | 36 | 1 | $1$ if lexical `POL = neg` (`not`, `never`) |
| `SF_QUES` | 37 | 1 | $1$ if lexical `SF = ques` (`Who`, `Does`, `Is`, `?`) |
| `CLAUSE_END` | 38 | 1 | $1$ if `HEAD` is a subtype of `punct` (`.` or `?`) |

Tokens outside the 70-word lexicon remain zero (and are rejected by `tokenize()`). Transparent NP modifiers such as `The`, `brave`, `first`, `mate`, and `Captain` write only into their `CAT` coordinates (`det`, `adj`, `title`) and leave `ENTITY`, `PRED`, and all semantic flags at zero—making arbitrarily long noun-phrase modifiers invisible to argument-linking heads.

Across the entire `HPSGTransformer`, there are **166,845** total parameters (dominated by the $4096 \times 39$ embedding table), of which **2,235 base parameters are nonzero**: 121 entries in `embedding.weight` and 2,114 entries across the compiled stick-breaking attention projections.

## 3. Tracing What the Compiled Operations Mean

To see how raw BPE token IDs turn into canonical facts and persistent weights, trace two sentences with very different surface syntax:

> (1) *“The brave first mate Starbuck always reports directly to Captain Ahab.”*
> (2) *“Queequeg was commanded by Starbuck.”*

followed by a transitive question:

> (3) *“Is Ahab over Queequeg?”*

### Step 1: Stick-breaking attention with compiled `CLAUSE_END` barriers

Rather than using positional embeddings (such as RoPE) or constructing explicit `cumsum`-based clause masks, `encode()` uses **stick-breaking attention** (Tan et al., ICLR 2025) [6]. Starting from a unit attention budget at query position $j$, each token $i$ encountered moving outward from $j$ breaks a proportion $\beta_{j,i} = \sigma(z_{j,i})$ of the remaining stick, leaving $\prod (1 - \beta)$ for farther tokens:

$$
A^{\leftarrow}_{j,i} = \beta_{j,i} \prod_{i < m < j} (1 - \beta_{j,m}) \quad (i < j), \qquad
A^{\rightarrow}_{j,i} = \beta_{j,i} \prod_{j < m < i} (1 - \beta_{j,m}) \quad (i > j),
$$

where $z_{j,i} = Q(x_j)^\top K(x_i)$ and products are evaluated in log-space via $\log \sigma(z)$ and cumulative sums of $\log \sigma(-z)$ for numerical stability [6].

Every HPSG selection schema has the form “a head of supertype $\tau_{\text{head}}$ selects the nearest dependent of supertype $\tau_{\text{dep}}$ in direction $D \in \{\text{left}, \text{right}, \text{bidir}\}$ without crossing a clause boundary.” Because every lexicon token has a one-hot leaf category ($\mathbf{1}_{17}^\top x_{i,\mathrm{CAT}} = 1$), the compiler encodes both **type unification** and the **clause-boundary barrier** directly into the signed query projection $W_Q \in \mathbb{R}^{17 \times 39}$ with logit scale $M = 30$:

$$
t_{\text{target}} = \min\!\bigl(1,\; b(\tau_{\text{dep}}) + b(\mathrm{punct})\bigr), \qquad
W_Q[:,\;\mathrm{CAT}] = M \Bigl( (2\, t_{\text{target}} - \mathbf{1})\, b(\tau_{\text{head}})^\top - \mathbf{1}\, (\mathbf{1} - b(\tau_{\text{head}}))^\top \Bigr),
$$

with $W_{K,\mathrm{cat}}[:,\;\mathrm{CAT}] = I_{17}$. Evaluating $z_{j,i} = Q(x_j)^\top K(x_i)$ yields exact two-level break logits:

- If token $j$ unifies with $\tau_{\text{head}}$ and token $i$ unifies with $\tau_{\text{dep}}$ **or** `punct`: $z_{j,i} = +M \implies \beta_{j,i} = \sigma(+30) \approx 1$.
- Otherwise (intervening modifiers, non-matching words, or any non-head query $j$): $z_{j,i} = -M \implies \beta_{j,i} = \sigma(-30) \approx 0$.

Two structural properties follow automatically:

1. **Implicit clause scoping:** Whenever a scan hits a `CLAUSE_END` punctuation token (`.` or `?`), $\beta \approx 1$ consumes the entire remaining stick so no token in an adjacent clause can receive weight. Because value projections map `punct` to zero (`ENTITY`, `POL_NEG`, and the non-punctuation indicator `v_cat_one` are all $0$ on `.` and `?`), punctuation acts as a silent, absorbing barrier. (For the bidirectional `QUES` head, `k_ques` matches `SF_QUES` or `CLAUSE_END`; `v_ques_left` zeros out `punct_ques` so a preceding question's `?` breaks the leftward stick without leaking interrogative force into the next clause, while `v_ques_right` reads the current clause's closing `?`.)
2. **Nearest-constituent recency bias:** When a scan encounters a matching dependent ($\tau_{\text{dep}}$), it likewise breaks the entire remaining stick ($\beta \approx 1$), suppressing any farther candidate in the same clause.

### Step 2: Compiled HPSG stick-breaking heads

Eight compiled stick-breaking heads execute in parallel with no positional encodings and no manual clause masks:

| Head | $\tau_{\text{head}}$ | $\tau_{\text{dep}}$ | Direction | Value read | Linguistic role |
|---|---|---|---|---|---|
| `SUBJ` | `pred_head` | `entity_noun` | `left` | `ENTITY` | Collect nearest subject entity to the left |
| `COMP` | `pred_head` | `entity_noun` | `right` | `ENTITY` | Collect nearest complement entity to the right |
| `WH` | `pred_head` | `wh_noun` | `left` | `1` (non-`punct`) | Detect fronted wh-filler (*Who/whom*) |
| `NEG` | `pred_head` | `adv_neg` | `bidir` | `POL_NEG` | Detect clause negation (*not/never*) |
| `DIRECT` | `pred_head` | `adv_direct` | `bidir` | `1` (non-`punct`) | Detect 1-hop modifier (*directly*) |
| `BE` | `v_part` | `aux_be` | `left` | `1` (non-`punct`) | Detect passive auxiliary (*is/was*) |
| `BY` | `v_part` | `prep_by` | `right` | `1` (non-`punct`) | Detect passive agent marker (*by*) |
| `QUES` | `pred_head` | `SF_QUES` | `bidir` | `v_ques_left` / `v_ques_right` | Detect interrogative force (`Who`, `Does`, `Is`, `?`) |

**Meaning of Steps 1–2:** In sentence (1), only `"reports"` unifies with `pred_head`. Its leftward `SUBJ` head passes through `always` ($\beta \approx 0$) and breaks the stick on `Starbuck` ($\beta \approx 1$), never even reaching `The`, `brave`, `first`, or `mate`; its rightward `COMP` head passes through `directly`, `to`, and `Captain` and breaks on `Ahab`. In sentence (2), `"commanded"` unifies with both `pred_head` and `v_part`, simultaneously gathering `Queequeg` (left), `Starbuck` (right), `has_be = 1` (from `"was"`), and `has_by = 1` (from `"by"`), while the preceding sentence's `.` absorbs any leftover stick. All syntactic dependencies are now **co-located at the single predicate head token**.

### Step 3: Unification and role-linking ReLU gates

At each token position, a small set of exact piecewise-linear ReLU gates transforms the gathered features into canonical semantic arguments $(\mathrm{PRED}, \mathrm{ARG}_1, \mathrm{ARG}_2)$:

**1. Passive voice as XOR.** A clause is passive when a participial verb sees both `aux_be` to its left and `prep_by` to its right:

$$
p_{\text{pass}} = \mathrm{ReLU}(h_{\text{be}} + h_{\text{by}} - 1).
$$

Passive voice flips the lexical argument order $r_{\text{inv}}$ via exact Boolean XOR:

$$
r_{\text{eff}} = \mathrm{ReLU}(r_{\text{inv}} - p_{\text{pass}}) + \mathrm{ReLU}(p_{\text{pass}} - r_{\text{inv}}).
$$

In sentence (2) (*“Queequeg was commanded by Starbuck.”*), `"commanded"` has $r_{\text{inv}} = 1$ and $p_{\text{pass}} = 1$, yielding $r_{\text{eff}} = 0$—so left (`Queequeg`) stays $\mathrm{ARG}_1$ (subordinate) and right (`Starbuck`) stays $\mathrm{ARG}_2$ (manager). Conversely, for a direct participle like `"followed"` ($r_{\text{inv}} = 0$), passive voice (*“Ahab was followed by Starbuck.”*) yields $r_{\text{eff}} = 1$ and swaps them. Both directions work from one uniform rule.

**2. Filler-gap (SLASH) wh-extraction.** In English wh-questions, `"Who"` sits at the front of the clause while leaving a gap in either subject or complement position. The model resolves the gap by checking which entity slot is unfilled:

$$
w_L = \mathrm{ReLU}(h_{\text{wh}} - h_{\text{subj}}), \qquad
w_R = \mathrm{ReLU}(h_{\text{wh}} + h_{\text{subj}} - h_{\text{comp}} - 1).
$$

Appending $w_L$ to `subj_ent` and $w_R$ to `comp_ent` forms 16-dimensional vectors $a_L, a_R$ (15 entities + 1 `WH` coordinate). In *“Who commanded Starbuck?”*, $h_{\text{subj}} = 0$, so `WH` fills $a_L$. In *“Who was Starbuck commanded by?”*, $h_{\text{subj}} = 1$ (`Starbuck`) and $h_{\text{comp}} = 0$, so `WH` fills $a_R$.

**3. Conditional argument swap.** When $r_{\text{eff}} = 1$, $a_L$ and $a_R$ swap exactly:

$$
\mathrm{arg}_1 = \mathrm{ReLU}(a_L - r_{\text{eff}}) + \mathrm{ReLU}(a_R + r_{\text{eff}} - 1),
$$

and symmetrically for $\mathrm{arg}_2$. This canonicalizes active, passive, and converse-preposition forms—for both statements and wh-questions—into the exact same $(\mathrm{PRED}, \mathrm{ARG}_1, \mathrm{ARG}_2)$ slots.

**4. Force, polarity, and transitivity gates.**

$$
g_{\text{fact}} = \mathrm{ReLU}(g_{\text{pred}} - h_{\text{ques}} - h_{\text{neg}}), \qquad
g_{\text{query}} = \mathrm{ReLU}(g_{\text{pred}} + h_{\text{ques}} - 1), \qquad
g_{\text{trans}} = \mathrm{ReLU}(t_{\text{lex}} - h_{\text{direct}}).
$$

Negated clauses ($h_{\text{neg}} = 1$) and questions ($h_{\text{ques}} = 1$) zero out $g_{\text{fact}}$, preventing them from ever writing to memory. Modifying a transitive predicate with `"directly"` zeroes $g_{\text{trans}}$, restricting lookup to a single hop.

### Step 4: Folding canonical facts into FFN weights (`memory.weight`)

To store multiple relations without cross-talk, `compile_facts()` forms the exact bilinear tensor product of `PRED` and `ARG` in $\{0, 1\}^{30}$ (for $P = 2$ relations and $E = 15$ entities) via a single ReLU layer gated by $g_{\text{fact}}$:

$$
k_t = \mathrm{vec}\!\left(\mathrm{ReLU}\bigl(\mathrm{pred}_{t,p} + \mathrm{arg}_{1,t,e} + g_{\text{fact},t} - 2\bigr)\right), \qquad
v_t = \mathrm{vec}\!\left(\mathrm{ReLU}\bigl(\mathrm{pred}_{t,p} + \mathrm{arg}_{2,t,e} + g_{\text{fact},t} - 2\bigr)\right),
$$

indexed over $(p, e) \in \{1,\dots,P\} \times \{1,\dots,E\}$. Because all inputs are binary, $\mathrm{ReLU}(a + b + g - 2) = a \cdot b \cdot g$ holds identically. Summing outer products across all $T$ tokens yields the dense feed-forward weight matrix:

$$
W_{\text{mem}} = \min\!\left(1,\; \sum_{t=1}^{T} v_t k_t^\top\right) \in \{0, 1\}^{30 \times 30}.
$$

**Meaning of Step 4:** Non-predicate tokens, negated clauses, and questions produce $k_t = v_t = 0$ and contribute zero noise. Every positive fact writes a $1$ at row $(p, \mathrm{arg}_2)$, column $(p, \mathrm{arg}_1)$ of `memory.weight` (`nn.Linear(30, 30, bias=False)`). Structurally, $W_{\text{mem}}$ is block-diagonal—a $15 \times 15$ adjacency matrix for `report_rel` in the upper-left block and an independent $15 \times 15$ adjacency matrix for `know_rel` in the lower-right block.

### Step 5: Direct lookup, transpose queries, and transitive reachability

A fresh `HPSGTransformer` loads only $W_{\text{mem}}$ into `self.memory.weight` and parses a single question into `(pred, arg1, arg2, is_trans)`. Forming query vectors $q_1$ (for `PRED` and `ARG1`) and $q_2$ (for `PRED` and `ARG2`) via the same ReLU tensor product:

- **Direct lookup (`is_trans = 0`):** computes $s^{(1)} = \min(1, W_{\text{mem}} q_1)$ (forward) or $\min(1, W_{\text{mem}}^\top q_2)$ (backward).
- **Transitive reachability (`is_trans = 1`):** iterates $s^{(k+1)} = \min(1, W s^{(k)})$ for $k = 1, \dots, E - 1$ (at most 14 hops) and accumulates $r = \max_k s^{(k)}$. Clamping to $[0, 1]$ guarantees cycle safety even if a passage asserts circular reporting.

The `WH` flags on $\mathrm{arg}_1$ and $\mathrm{arg}_2$ select the readout mode:
- `wh2 = 1` (*“Who is above Queequeg?”*): forward reach from $q_1$ returns every reachable entity (`["Ahab", "Starbuck"]`).
- `wh1 = 1` (*“Who was commanded by Starbuck?”*): backward reach via $W_{\text{mem}}^\top$ from $q_2$ returns `["Queequeg"]`.
- `wh1 = wh2 = 0` (*“Is Ahab over Queequeg?”*): inner product $r(q_1)^\top q_2 > 0.5$ returns `True`. In sentence (3), `"over"` has `ROLE = inverse` and `TRANS = trans`, so `Ahab` maps to $\mathrm{ARG}_2$, `Queequeg` maps to $\mathrm{ARG}_1$, and two hops of $W_{\text{mem}}$ (`Queequeg -> Starbuck -> Ahab`) fire on `Ahab`'s coordinate.

## 4. Evaluation, Isolation, and Behavioral Controls

### Isolated two-process experiment

Following the strict isolation protocol of our companion studies, `tdl_hpsg.py` runs two completely separate Python subprocesses:

1. **Process 1 (`read`):** Compiles two multi-sentence English passages into $30 \times 30$ tensors (`original.pt` and `edited.pt`) and exits, discarding all text and activations.
   - `original` (10 sentences): mixes active verbs, passive voice (*“Queequeg was commanded by Starbuck.”*), converse prepositions (*under*, *above*), transparent NP modifiers (*“The brave first mate Starbuck”*, *“the bold sailor Tashtego”*), two negated distractors (*“Starbuck does not report to Stubb.”*, *“Ahab is never under Starbuck.”*), and a second relation (*“The quiet sailor Ishmael still knows Queequeg.”*, *“Ishmael does not know Ahab.”*).
   - `edited` (9 sentences): switches Starbuck’s manager from Ahab to Stubb using passive voice (*“The brave first mate Starbuck was commanded by Stubb.”*), negates *Starbuck reports to Ahab*, and adds *“Ishmael knows Ahab.”*
2. **Process 2 (`ask`):** Instantiates a fresh `HPSGTransformer`, evaluates 22 English probes under three conditions (`original`, `blank` with zero memory, and `edited`), and returns only the answers.

### Summary of experimental and unit-test results

| Evaluation suite / control | Scope | Score | Key property verified |
|---|---|---:|---|
| Isolated 2-process (`original`) | 22 probes (wh + polar) | **22/22** | End-to-end read $\to$ fold $\to$ interrogate across processes |
| Isolated 2-process (`blank`) | 22 probes, zero memory | **22/22** | Returns `[]` / `False` on all probes without `memory.weight` |
| Isolated 2-process (`edited`) | 22 probes (12 flipped) | **22/22** | Selective weight update tracks passive edit and transitive effects |
| Fact paraphrase invariance | 10 diverse fact phrasings | **10/10** | Bitwise-identical `memory.weight` (`torch.equal`) across all 10 |
| Question paraphrase invariance | 21 question phrasings | **21/21** | Active, passive, converse, filler-gap wh, and polar all agree |
| Negation suppression | 4 negated statements | **4/4** | Compiled memory sum $\sum |W_{\text{mem}}| = 0.0$ |
| Multi-relation & transitivity | 10 chain/direct/know probes | **10/10** | 2-hop `report_rel` succeeds; `directly` and `know_rel` stay 1-hop |
| Stick-breaking barrier & recency | Mixed Q+fact & 2-entity clause | **2/2** | `?` barrier blocks cross-clause leak; leftward head picks nearest entity |
| Lattice & compiler determinism | `test_tdl_hpsg.py` (9 tests) | **9/9** | Exact bitvector unification, identical weights across runs |

**A subtle behavioral check on transitivity under edits.** In the `edited` passage, Starbuck moves from reporting to Ahab to being commanded by Stubb, while Stubb still reports to Ahab (`Stubb -> Ahab`). The updated model reflects all three consequences simultaneously:

- *“Does Starbuck report directly to Ahab?”* flips from **`True` $\to$ `False`** (the direct 1-hop edge was removed).
- *“Is Ahab above Starbuck?”* remains **`True`** (Ahab is still transitively above Starbuck via Stubb).
- *“Who is above Queequeg?”* expands from **`["Ahab", "Starbuck"]` $\to$ `["Ahab", "Starbuck", "Stubb"]`** (a 3-hop chain `Queequeg -> Starbuck -> Stubb -> Ahab`).

Meanwhile, *“Does Ishmael report to Queequeg?”* stays `False` even though Ishmael knows Queequeg, and *“Does Queequeg know Ahab?”* stays `False` on a 2-hop `know_rel` chain (`Queequeg -> Starbuck -> Ahab`) because `know_rel` is declared `TRANS intrans` in `reporting.tdl`.

## 5. What the Construction Establishes

Across the three experiments in this series, a coherent picture emerges:

1. **Linear-attention memory is a graph operator** ([two-hop-linear-attention.md](two-hop-linear-attention.md)): $W = K^\top V$ stores directed edges, and repeated multiplication executes multi-hop traversal.
2. **Reading compiles into persistent weights** ([compiling-facts-into-transformer-weights.md](compiling-facts-into-transformer-weights.md)): self-attention co-locates syntactic roles onto a single token so an outer product folds transient activations into an FFN matrix across processes.
3. **Linguistic grammar compiles into the transformer itself (this work):** replacing fixed positional offsets and explicit clause masks with a compiled LinGO-style TDL/HPSG type lattice and **Tan et al. (2025) stick-breaking attention** [6] decouples *surface syntax* from *semantic storage*. A 2,235-nonzero-parameter compiled transformer—with no LayerNorms, no positional embeddings, and zero training steps—absorbs arbitrary NP modifiers, active/passive alternations, converse prepositions, filler-gap wh-extraction, negation, multiple relations, and lexicalized transitivity inside standard tensor operations over raw BPE token IDs.

**Why there are no LayerNorms—and what changes under gradient training.** `HPSGTransformer` omits LayerNorm (and SwiGLU) entirely: its residual stream is a flat, heterogeneous binary bank where exact $\{0, 1\}$ amplitudes encode truth values and type membership, and its weights are frozen (`requires_grad_(False)`), so no backward pass ever runs. Standard LayerNorm would project those binary slots onto a unit sphere and destroy the compiled threshold gates (`ReLU(a + b - 1)`). By contrast, if one wanted to *fine-tune* or backpropagate through a compiled grammatical skeleton—learning new lexical entries or soft semantics without exploding gradients or erasing compiled amplitudes—a scale-preserving parameterization (such as Lorentz/Minkowski 4-vector blocks that preserve rest mass, or lifted dissipative operations for reversible backprop) paired with stick-breaking attention would be the natural bridge.

**Explicit boundaries and next steps.** The construction is intentionally sharp about what it does *not* yet solve:

- **Single-token BPE lexicon:** Each of the 70 lexical stems must map to a single token in `tokenizer.json`; multi-token words (e.g., capitalized `Did` or `Was`) require a subword-composition layer.
- **Flat clause structure:** Stick-breaking barriers segment on `.` and `?` and attach to the nearest matching constituent, without embedded relative clauses (*“Starbuck, who reports to Ahab, commanded Queequeg”*), coordination, or nested quantification.
- **Closed entity and predicate inventory:** `memory.weight` allocates fixed orthogonal slots for 15 entities and 2 predicates. Generalizing the fact memory to an open **Subject–Verb–Object (SVO) associative database**—using distributed or random-projection keys over arbitrary BPE vocabularies rather than a pre-enumerated entity table—is the natural next experiment.

**Reproduction.** Run `/work/agi2/.venv-container/bin/python poyaysis/ex03/tdl_hpsg.py` for the isolated two-process experiment, `/work/agi2/.venv-container/bin/python -m unittest discover -s poyaysis/ex03/tests -v` for the 9-test suite, or `/work/agi2/.venv-container/bin/python poyaysis/ex03/chat_hpsg.py` for an interactive REPL (`:sample`, `:spec`, `:memory`, `:vocab`). [Grammar](../poyaysis/ex03/reporting.tdl) · [Compiler & Experiment](../poyaysis/ex03/tdl_hpsg.py) · [Interactive REPL](../poyaysis/ex03/chat_hpsg.py) · [Tests](../poyaysis/ex03/tests/test_tdl_hpsg.py)

## References

1. C. Pollard and I. A. Sag. *Head-Driven Phrase Structure Grammar*. University of Chicago Press, 1994.
2. A. Copestake. *Implementing Typed Feature Structure Grammars*. CSLI Publications, 2002.
3. D. Flickinger. [On Building a More Efficient Grammar by Exploiting Types](https://doi.org/10.1017/S1351324900002370). *Natural Language Engineering*, 6(1):15–28, 2000.
4. D. Lindner et al. [Tracr: Compiled Transformers as a Laboratory for Interpretability](https://arxiv.org/abs/2301.05062). NeurIPS, 2023.
5. I. Schlag, K. Irie, and J. Schmidhuber. [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html). ICML, 2021.
6. S. Tan, S. Yang, A. Courville, R. Panda, and Y. Shen. [Scaling Stick-Breaking Attention: An Efficient Implementation and In-depth Study](https://arxiv.org/abs/2410.17980). *ICLR*, 2025.
