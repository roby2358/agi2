# Ex23 — Compiling a LoRA from an analogy

**Can we write the adapter directly from two maps?** Yes for this revision. Sixteen numbers change the answer to one question while preserving the answers to the other three. We ran no optimizer steps.

## Replay the compiled artifacts

From the repository root run `.venv/bin/python poyaysis/ex23/replay.py`.
For a standalone demo copy replay.py, heads.npz, wolf.npz and manifest.json into an empty folder and run `python replay.py` with NumPy installed. The script checks the artifact hashes, computes query/key attention, and applies the frozen value and output weights. It never loads the graphs or target answers.

| Input | Original | Rank one | Rank four | Adapter off |
|---|---|---|---|---|
| king | alpha | wolf | wolf | alpha |
| governor | beta | beta | beta | beta |
| province | group | group | group | group |
| kingdom | pack | pack | pack | pack |

For an individual query from this directory use

```python
from replay import load
model = load()["leadership"]
print(model.query("king"))
print(model.query("king", rank=1))
print(model.query("king"))
```

The bundle includes three independent ex17 routes (including the composed kingdom → fleet), the two slot transformations from ex21 and the ex18 leadership trial. The first three describe the original worlds. The leadership trial has its own five-coordinate basis. Its adapter does not change those separate snapshots.

## What was compiled

Start with the king who rules the kingdom and appoints the governor. Initially alpha leads the pack. When wolf also leads, two optimal assignments survive. We reject installation at this stage. When wolf additionally appoints beta, one correspondence wins. Fit the two unambiguous maps as in ex18. Retain an unused wolf coordinate from the start.

Stack the value projections into V and concatenate the output blocks into O. All heads route to the same input, so on the payload subspace the target rows of OV implement the original map. The desired change D is the new map minus that product. Solve

    ΔO = D V⁺
    check ΔO V = D
    ΔO ≈ B A

Here V⁺ is the Moore–Penrose pseudoinverse. A truncated SVD splits the singular values evenly between B and A. Pad B with zero rows outside the target block. This leaves queries, keys, values and the residual stream layout intact. The negative control demands a new response to the zero padding direction. V discards that direction, so the compiler rejects the update.

## Reproduction and checks

Run `sh poyaysis/ex23/build.sh` to rebuild from the repository using ex08, ex14, ex15, ex17 and ex21. The build saves the actual weights and reference matrices separately. The reported Frobenius errors compare hard routing with the full fitted target. The default replay uses soft attention. All four answers survived at every rank.

| Rank | Adapter scalars | Matrix error |
|---|---:|---:|
| 1 | 16 | 5.59e-6 |
| 2 | 32 | 2.50e-6 |
| 3 | 48 | 5.00e-11 |
| 4 | 64 | 3.11e-16 |

The 12 by 4 output projection has 48 scalars. Only ranks one and two save parameters against replacing that projection. The dominant change is the reassignment of leadership. Small differences in the fitted coefficients remain even where the decoded roles agree.

The full factors are in wolf.npz. The standalone PyTorch adapter rank1.pt contains only w_o.a.weight and w_o.b.weight. It targets this bundle's concatenated output projection with rank and alpha both one. Load with torch.load using weights_only=True. See verify.py for the exact construction with semantic/src/lora.py. We verified reloading, soft and hard execution, merging into a plain linear layer, rollback using the untouched base, and all 24 ex21 passive examples.

The result depends on a known target operator and a compatible representation. It says nothing yet about which weights to edit in an arbitrary pretrained language model. The choice of world, resolution of ambiguity and decision to install the adapter are external to the heads.
