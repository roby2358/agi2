# ex129a · Associative Memory Head Inside the Loop (Multi-Hop Chaining)

## Question

Does placing a live Projected-Delta associative matrix $M_t$ **inside** the
loop ($q^{(k+1)} = \mathrm{unit}(M_t q^{(k)})$) enable multi-hop associative
chaining (`A → B → C [→ D]`) where frozen-query controls mathematically fail,
and how does it behave on Whitman's 38 held-out poems?

## Part 1 · Controlled 2-Hop & 3-Hop Associative Chaining (`500` episodes, `6` distractors, counterfactual swaps)

| Codebook | Task | `K1_1hop` | `K2_loop` | `K3_loop` | `K3_frozen` |
|---|---|---:|---:|---:|---:|
| **`D27_compiled`** | 2-hop | `49.3%` (`16.0%` both) | **`100.0%` (`100.0%`, `+0.927`)** | `46.3%` (`21.8%`) | `48.5%` (`15.4%`) |
| **`D27_compiled`** | 3-hop | `48.9%` (`15.6%`) | `50.1%` (`18.2%`) | **`100.0%` (`100.0%`, `+0.900`)** | `49.8%` (`16.0%`) |
| `Random_64D` | 3-hop | `50.7%` (`17.8%`) | `48.2%` (`18.8%`) | `100.0%` (`100.0%`, `+0.870`) | `50.2%` (`17.0%`) |
| `PPMI_SVD_64D` | 3-hop | `47.9%` (`12.0%`) | `49.7%` (`18.4%`) | `99.6%` (`99.2%`, `+0.794`) | `47.5%` (`11.2%`) |

- **Exact dissociation:** Dynamic re-querying of $M_t$ solved 2-hop and 3-hop
  counterfactual chains at **`100.0%` both-world reversal** with zero gradient
  descent, while 1-hop (`K1_1hop`) and frozen-query (`K3_frozen`) sat at chance.
- **`D27_compiled` beat `Random_64D` and `PPMI_SVD_64D` on 3-hop margin**
  (`+0.900` vs. `+0.870` vs. `+0.794`) because minimizing co-occurrence
  interference reduces multi-hop noise accumulation.
- **Overshoot observation:** On 2-hop chains, `K3_loop` dropped back to chance
  (`46.3%`), confirming that variable-length chains require halting or
  per-hop readouts rather than blindly taking the final hop.

## Part 2 · Natural Verse (`38` held-out Whitman poems, `17,157` BPE targets)

All arms (`B_hop1`, `C_hop2_loop`, `D_hop3_loop`, `E_hop3_frozen`) scored
`6.9312` bits/token (identical to `A_prelude`).

**Diagnosis:** Passing live `D27` associative reads through a **static
corpus-fitted ridge Coda** averages passage-specific bindings to zero. To
express live multi-hop chains in natural text, the Coda must decode retrieved
`D27` codes directly via **codebook similarity** ($r^{(k)} \cdot C^\top$, as
in Part 1) rather than a static linear projection.
