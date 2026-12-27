---
name: call-response
description: Reproduce the ex98 intertwiner recognition checks.
---
Build Whitman with `just cc-build` in ../ex97. Here use `just cc-run` for results.json and `just cc-test` for invariants.
Run `just cc-geometry` to reproduce geometry.json and the material probes.
Run `just cc-preserve` to compare geometry-preserving intertwiners in preserve.json.
Run `just cc-material` for the eight-pair SVD and leave-one-out checks in material_svd.json.
Run `just cc-frame` for the explicit material phrase comparison in frame.json.
Run `just cc-relations` for the relation-conditioned tensor study in relations.json.
